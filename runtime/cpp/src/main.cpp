#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "bsnn_model_load.h"
#include "image_process.h"
#include "benchmark_timing.h"
using namespace std;

// Minimal .npy writer (little-endian, C order) for the -d debug dump.
template <typename T>
static bool save_npy(const std::string& path, const T* data, const std::vector<size_t>& shape, const char* descr)
{
    std::string dims;
    size_t n = 1;
    for (size_t d : shape) { dims += std::to_string(d) + ", "; n *= d; }
    std::string dict = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    dict += std::string((64 - (10 + dict.size() + 1) % 64) % 64, ' ') + "\n";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    const uint16_t hlen = static_cast<uint16_t>(dict.size());
    bool ok = std::fwrite(magic, 1, 8, f) == 8 && std::fwrite(&hlen, 2, 1, f) == 1 &&
              std::fwrite(dict.data(), 1, dict.size(), f) == dict.size() &&
              std::fwrite(data, sizeof(T), n, f) == n;
    return std::fclose(f) == 0 && ok;
}

// -d DIR: input_u8.npy (3xHxW BGR planar, the NPU input), out<k>.npy (HxWxC dequantized float32,
// same layout as PyBSNN; for split models the part2 outputs), dets.txt (cls0 score x1 y1 x2 y2,
// original pixels).
static void dump_debug(const std::string& dir, const std::vector<uchar>& input_buf, int in_h, int in_w,
                       const BSNN_MODEL& model, const std::vector<ObjInfo>& dets)
{
    save_npy(dir + "/input_u8.npy", input_buf.data(),
             {3, static_cast<size_t>(in_h), static_cast<size_t>(in_w)}, "|u1");
    for (int k = 0; k < static_cast<int>(model.GetOutputTensorCount()); ++k) {
        int h = 0, w = 0, c = 0;
        const std::vector<float> o = dequant_output_hwc(model, k, h, w, c);
        save_npy(dir + "/out" + std::to_string(k) + ".npy", o.data(),
                 {static_cast<size_t>(h), static_cast<size_t>(w), static_cast<size_t>(c)}, "<f4");
    }
    FILE* f = std::fopen((dir + "/dets.txt").c_str(), "w");
    if (f) {
        for (const ObjInfo& d : dets) {
            std::fprintf(f, "%d %.6f %.4f %.4f %.4f %.4f\n", d.classId - 1, d.score, d.x1, d.y1, d.x2, d.y2);
        }
        std::fclose(f);
    }
    printf("-> Dumped input, %u outputs and %zu detections to %s\n", model.GetOutputTensorCount(),
           dets.size(), dir.c_str());
}

// datasets/imagenet/imagenet_classes.txt: "<synset>\t<name, ...>" per line -> first name per class.
static std::vector<std::string> load_class_names(const std::string& path)
{
    std::vector<std::string> names;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        const size_t tab = line.find('\t');
        std::string name = tab == std::string::npos ? line : line.substr(tab + 1);
        const size_t comma = name.find(',');
        names.push_back(comma == std::string::npos ? name : name.substr(0, comma));
    }
    return names;
}

static std::string detect_task(const BSNN_MODEL& model, const std::string& cli_task)
{
    if (!cli_task.empty() && cli_task != "auto") return cli_task;
    if (!model.GetInputAttrs().empty() && model.GetInputAttrs()[0].dims[0] == 224) return "cls";
    const uint32_t n = model.GetOutputTensorCount();
    if (n == 7) return "seg";
    if (n == 6) return "pose";
    if (n == 1) return "cls";
    return "det";
}

// Two-stage split models: feed part1 outputs into part2 inputs. Tensors are paired by
// (C, H, W) because part1 output order and part2 input order differ. When dtype or scale
// differ (part1 may emit INT16, part2 takes INT8), each value is dequantized with the
// part1 scale and requantized with the part2 scale as floor(x / s + 0.5), the same rule
// as runtime/python/yolo_split.py and the part2 calibration data.
static bool run_chained_part2(BSNN_MODEL& part1, BSNN_MODEL& part2,
                              std::vector<std::vector<uint8_t>>& p2_bufs,
                              long long& total_us)
{
    const auto& p1_outs = part1.GetOutputAttrs();
    const auto& p2_ins = part2.GetInputAttrs();
    std::vector<uint8_t*> ptrs(p2_ins.size());
    std::vector<size_t> sizes(p2_ins.size());
    p2_bufs.resize(p2_ins.size());

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t j = 0; j < p2_ins.size(); ++j) {
        const bsnn_tensor_attr_t& ia = p2_ins[j];
        int match = -1;
        for (size_t k = 0; k < p1_outs.size(); ++k) {
            if (p1_outs[k].dims[0] == ia.dims[0] && p1_outs[k].dims[1] == ia.dims[1] &&
                p1_outs[k].dims[2] == ia.dims[2]) {
                match = static_cast<int>(k);
                break;
            }
        }
        if (match < 0) {
            cerr << "Error: part2 input " << j << " (" << ia.dims[0] << "x" << ia.dims[1] << "x" << ia.dims[2]
                 << ") has no part1 output of the same shape; check that -m and --m2 belong to the same model"
                 << endl;
            return false;
        }
        const bsnn_tensor_attr_t& oa = p1_outs[match];
        const std::vector<float> os = BSNN_MODEL::QuantScales(oa);
        const std::vector<float> is = BSNN_MODEL::QuantScales(ia);
        const size_t op = tensor_pixel_pitch(oa);
        const size_t ip = tensor_pixel_pitch(ia);
        if (oa.dtype == ia.dtype && os == is && op == ip && oa.size == ia.size) {
            ptrs[j] = part1.OutputVa(match);
            sizes[j] = oa.size;
            continue;
        }
        p2_bufs[j].assign(ia.size, 0);
        const uint8_t* src = part1.OutputVa(match);
        uint8_t* dst = p2_bufs[j].data();
        const bool src16 = oa.dtype == BSNN_TENSOR_INT16;
        const bool dst16 = ia.dtype == BSNN_TENSOR_INT16;
        const long lo = dst16 ? -32768L : -128L;
        const long hi = dst16 ? 32767L : 127L;
        const size_t channels = ia.dims[0];
        const size_t pixels = static_cast<size_t>(ia.dims[1]) * ia.dims[2];
        std::vector<float> s_out(channels), s_in(channels);
        for (size_t c = 0; c < channels; ++c) {
            s_out[c] = BSNN_MODEL::ScaleAt(os, static_cast<int>(c));
            s_in[c] = BSNN_MODEL::ScaleAt(is, static_cast<int>(c));
        }
        for (size_t p = 0; p < pixels; ++p) {
            for (size_t c = 0; c < channels; ++c) {
                const size_t se = p * op + c;
                const float q = src16 ? reinterpret_cast<const int16_t*>(src)[se]
                                      : reinterpret_cast<const int8_t*>(src)[se];
                const float x = q * s_out[c];  // dequantized part1 value, as PyBSNN returns it
                const long v = std::max(lo, std::min(hi, static_cast<long>(std::floor(x / s_in[c] + 0.5f))));
                if (dst16) reinterpret_cast<int16_t*>(dst)[p * ip + c] = static_cast<int16_t>(v);
                else reinterpret_cast<int8_t*>(dst)[p * ip + c] = static_cast<int8_t>(v);
            }
        }
        ptrs[j] = dst;
        sizes[j] = ia.size;
    }
    const bool ok = part2.Run(ptrs, sizes);
    const auto t1 = std::chrono::steady_clock::now();
    // Reported chain latency = part1 run+wait + requantization + part2 input copy + part2 run+wait.
    const long long requant_p2_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    total_us = part1.LastInferUs() + requant_p2_us;
    return ok;
}

bsnn_ret_t run_inference(cv::Mat& img, BSNN_MODEL& bsnn_model, BSNN_MODEL* model2,
                         Timer& time, Timer& fps, bool fused_output,
                         const std::string& task_cli, const std::string& dump_dir,
                         const std::vector<std::string>& class_names) {
    cv::Mat input_image;
    time.reset();
    fps.reset();
    int orig_w = img.cols;
    int orig_h = img.rows;
    const int in_w = bsnn_model.GetInputAttrs().empty() ? IMG_WIDTH : static_cast<int>(bsnn_model.GetInputAttrs()[0].dims[0]);
    const int in_h = bsnn_model.GetInputAttrs().empty() ? IMG_HEIGHT : static_cast<int>(bsnn_model.GetInputAttrs()[0].dims[1]);
    BSNN_MODEL* active_model = model2 ? model2 : &bsnn_model;
    const std::string task = detect_task(*active_model, task_cli);
    if (task == "cls") preprocess_cls(img, input_image, in_w);
    else preprocess(img, input_image);
    if (input_image.cols != in_w || input_image.rows != in_h || input_image.channels() != 3) {
        cerr << "Error: preprocessed image is " << input_image.cols << "x" << input_image.rows
             << " but the model input is " << in_w << "x" << in_h << endl;
        return BSNN_ERR_FAIL;
    }

    // HWC BGR -> planar BGR (the NPU input stage converts to RGB). input_buf is the logical
    // 3xHxW tensor (also what -d dumps); npu_buf adds the row padding of the input tensor
    // (e.g. 224-wide rows are padded to a 256-element pitch).
    if (!input_image.isContinuous()) input_image = input_image.clone();
    std::vector<uchar> input_buf(3 * static_cast<size_t>(in_h) * in_w);
    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < in_h; i++) {
            for (int j = 0; j < in_w; j++) {
                input_buf[(static_cast<size_t>(c) * in_h + i) * in_w + j] = input_image.data[3 * (i * in_w + j) + c];
            }
        }
    }
    const bsnn_tensor_attr_t& in_attr = bsnn_model.GetInputAttrs()[0];
    const size_t row_pitch = std::max<size_t>(in_attr.pitches[0], static_cast<size_t>(in_w));
    const size_t plane_rows = std::max<size_t>(in_attr.pitches[1], static_cast<size_t>(in_h));
    std::vector<uchar> padded_buf;
    const std::vector<uchar>* npu_buf = &input_buf;
    if (row_pitch != static_cast<size_t>(in_w) || plane_rows != static_cast<size_t>(in_h)) {
        padded_buf.assign(3 * plane_rows * row_pitch, 0);
        for (int c = 0; c < 3; c++) {
            for (int i = 0; i < in_h; i++) {
                std::memcpy(&padded_buf[(c * plane_rows + i) * row_pitch],
                            &input_buf[(static_cast<size_t>(c) * in_h + i) * in_w], in_w);
            }
        }
        npu_buf = &padded_buf;
    }
    cout << "-> preprocess time : " << time.elapsed() << " ms" << endl;
    // step 2 模型推理
    time.reset();
    if (!bsnn_model.Run(const_cast<uchar*>(npu_buf->data()), npu_buf->size())) {
        return BSNN_ERR_FAIL;
    }
    std::vector<std::vector<uint8_t>> p2_bufs;
    long long infer_us = bsnn_model.LastInferUs();
    if (model2) {
        if (!run_chained_part2(bsnn_model, *model2, p2_bufs, infer_us)) {
            bsnn_model.ReleaseOutputBuffer();
            return BSNN_ERR_FAIL;
        }
        bsnn_model.ReleaseOutputBuffer();
    }
    bst_benchmark::print_engine_inference_stats(active_model->engine_label(), infer_us);
    // step 3 后处理
    time.reset();
    std::vector<ObjInfo> result;
    if (task == "cls") {
        std::vector<std::pair<int, float>> top5;
        yolo_cls_postprocess(*active_model, top5);
        printf("-> post process time : %.1f ms\n", time.elapsed_micro() / 1000.0);
        if (!dump_dir.empty()) dump_debug(dump_dir, input_buf, in_h, in_w, *active_model, result);
        auto name_of = [&](int id) {
            return id >= 0 && static_cast<size_t>(id) < class_names.size() ? " " + class_names[id] : std::string();
        };
        for (size_t i = 0; i < top5.size(); ++i) {
            printf("Top-%zu: class %d%s (%.2f%%)\n", i + 1, top5[i].first, name_of(top5[i].first).c_str(),
                   top5[i].second * 100.0f);
        }
        if (!top5.empty()) {
            char label[128];
            std::snprintf(label, sizeof(label), "top-1: class %d%s (%.1f%%)", top5[0].first,
                          name_of(top5[0].first).c_str(), top5[0].second * 100.0f);
            cv::putText(img, label, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
        }
    } else if (task == "seg") {
        std::vector<cv::Mat> masks;
        yolo_seg_postprocess(*active_model, orig_w, orig_h, result, masks);
        cout << "-> The number of objects detected: " << result.size() << endl;
        printf("-> post process time : %.1f ms\n", time.elapsed_micro() / 1000.0);
        if (!dump_dir.empty()) dump_debug(dump_dir, input_buf, in_h, in_w, *active_model, result);
        draw_seg(img, result, masks);
    } else if (task == "pose") {
        std::vector<std::vector<float>> kpts;
        yolo_pose_postprocess(*active_model, orig_w, orig_h, result, kpts);
        cout << "-> The number of objects detected: " << result.size() << endl;
        printf("-> post process time : %.1f ms\n", time.elapsed_micro() / 1000.0);
        if (!dump_dir.empty()) dump_debug(dump_dir, input_buf, in_h, in_w, *active_model, result);
        draw_pose(img, result, kpts);
    } else {
        yolo_det_postprocess(*active_model, orig_w, orig_h, result, fused_output);
        cout << "-> The number of objects detected: " << result.size() << endl;
        printf("-> post process time : %.1f ms\n", time.elapsed_micro() / 1000.0);
        if (!dump_dir.empty()) dump_debug(dump_dir, input_buf, in_h, in_w, *active_model, result);
        draw_bboxes(img, result);
    }
    active_model->ReleaseOutputBuffer();
    return BSNN_SUCC;
}

static void print_usage(const char* prog)
{
    printf("Usage: %s -i <image> -m <model_dir> [--m2 <part2_model_dir>] [--task auto|det|seg|pose|cls]\n"
           "          [-o <result.jpg>] [-d <dump_dir>] [-l <imagenet_classes.txt>] [-e auto|top|lite]\n"
           "  --m2    part2 package of a two-stage split model (-m is then the part1 package)\n"
           "  --task  default auto: cls for 224x224 input, else seg/pose/det by output count (7/6/3)\n"
           "  -d      dump the NPU input, dequantized outputs and detections for comparison\n"
           "  -l      class list for cls models (datasets/imagenet/imagenet_classes.txt); ids only if omitted\n", prog);
}

int main(int argc, char* argv[])
{
    std::string in_image_path = "./input.jpg";
    std::string bsnn_model_path = "./model";
    std::string m2_path;
    std::string task_cli = "auto";
    std::string out_image_path = "./inferresult.jpg";
    std::string dump_dir;
    std::string labels_path;
    bool fused_output = true; // fused heads
    cv::Mat img;
    const char* engine_cli = nullptr;
    for (int i = 1; i < argc; i++) {
        if (bst_bsnn::parse_engine_cli(argc, argv, i, &engine_cli)) {
            continue;
        } else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            in_image_path = argv[++i];
        } else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            bsnn_model_path = argv[++i];
        } else if (strcmp(argv[i], "--m2") == 0 && i + 1 < argc) {
            m2_path = argv[++i];
        } else if (strcmp(argv[i], "--task") == 0 && i + 1 < argc) {
            task_cli = argv[++i];
        } else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            out_image_path = argv[++i];
        } else if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) {
            dump_dir = argv[++i];
        } else if (strcmp(argv[i], "-l") == 0 && i + 1 < argc) {
            labels_path = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }
    if (task_cli != "auto" && task_cli != "det" && task_cli != "seg" && task_cli != "pose" && task_cli != "cls") {
        cerr << "Error: unknown --task '" << task_cli << "' (expected auto|det|seg|pose|cls)" << endl;
        return -1;
    }
    // 兼容旧的参数解析方式 (如果没有使用 -i/-m/-o 标识)
    if (argc > 1 && argv[1][0] != '-') {
        if(2 <= argc) {
            in_image_path = argv[1];
        }
        if(3 <= argc) {
            bsnn_model_path = argv[2];
        }
    }
    const auto target_engine = bst_bsnn::resolve_target_engine(engine_cli);
    BSNN_MODEL bsnn_model(bsnn_model_path, 1, target_engine);
    if (!bsnn_model.model_init_succ_) {
        cerr << "Error: Model initialization failed" << endl;
        return -1;
    }
    std::unique_ptr<BSNN_MODEL> model2;
    if (!m2_path.empty()) {
        model2.reset(new BSNN_MODEL(m2_path, 1, target_engine));
        if (!model2->model_init_succ_) {
            cerr << "Error: Model2 initialization failed" << endl;
            return -1;
        }
    }
    Timer time, fps;
    img = cv::imread(in_image_path);
    if (img.empty()) {
        cerr << "Error: cannot read image " << in_image_path << endl;
        return -1;
    }
    const std::vector<std::string> class_names = labels_path.empty() ? std::vector<std::string>{} : load_class_names(labels_path);
    bsnn_ret_t ret = run_inference(img, bsnn_model, model2.get(), time, fps, fused_output, task_cli, dump_dir, class_names);
    if (ret != BSNN_SUCC) {
        cerr << "Error: Program execution failed with code " << ret << endl;
        return -1;
    }
    if (!out_image_path.empty()) {
        cv::imwrite(out_image_path, img);
        cout << "-> Saved result to: " << out_image_path << endl;
    }
    printf("SUCCESS\n");
    return 0;
}
