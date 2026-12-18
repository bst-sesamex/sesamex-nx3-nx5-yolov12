#include "image_process.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>
#include "coco_info.h"
using namespace std;

// Kept in step with runtime/python/yolo_det_process.py: same letterbox, same
// decode (exact DFL softmax), same best-class selection on dequantized logits,
// same class-aware hard NMS. C++ and Python give the same boxes for the same
// NPU output.

size_t tensor_elem_bytes(const bsnn_tensor_attr_t& a)
{
    return (a.dtype == BSNN_TENSOR_INT16 || a.dtype == BSNN_TENSOR_UINT16) ? 2 : 1;
}

size_t tensor_pixel_pitch(const bsnn_tensor_attr_t& a)
{
    // pitches[0] is the per-pixel channel stride. If it does not fit the buffer as an
    // element count it is a byte count, so convert it.
    const size_t bpe = tensor_elem_bytes(a);
    size_t pitch = std::max<size_t>(a.pitches[0], a.dims[0]);
    if (pitch * a.dims[1] * a.dims[2] * bpe > a.size && pitch % bpe == 0) pitch /= bpe;
    return pitch;
}

Letterbox letterbox_params(int src_w, int src_h)
{
    Letterbox lb;
    lb.r = std::min(IMG_WIDTH / static_cast<double>(src_w), IMG_HEIGHT / static_cast<double>(src_h));
    lb.new_w = static_cast<int>(std::floor(src_w * lb.r + 0.5));
    lb.new_h = static_cast<int>(std::floor(src_h * lb.r + 0.5));
    lb.top = (IMG_HEIGHT - lb.new_h) / 2;
    lb.bottom = IMG_HEIGHT - lb.new_h - lb.top;
    lb.left = (IMG_WIDTH - lb.new_w) / 2;
    lb.right = IMG_WIDTH - lb.new_w - lb.left;
    return lb;
}

void preprocess(const cv::Mat& src, cv::Mat& dst)
{
    const Letterbox lb = letterbox_params(src.cols, src.rows);
    cv::resize(src, dst, cv::Size(lb.new_w, lb.new_h), 0.0, 0.0, cv::INTER_LINEAR);
    cv::copyMakeBorder(dst, dst, lb.top, lb.bottom, lb.left, lb.right, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));
}

void preprocess_cls(const cv::Mat& src, cv::Mat& dst, int size)
{
    const double r = static_cast<double>(size) / std::min(src.cols, src.rows);
    const int nw = std::max(size, static_cast<int>(std::floor(src.cols * r + 0.5)));
    const int nh = std::max(size, static_cast<int>(std::floor(src.rows * r + 0.5)));
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(nw, nh), 0.0, 0.0, cv::INTER_LINEAR);
    const int top = (nh - size) / 2;
    const int left = (nw - size) / 2;
    dst = resized(cv::Rect(left, top, size, size)).clone();
}

static inline float sigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

static inline cv::Scalar darker(const cv::Scalar &c, double factor = 0.8)
{
    return cv::Scalar(std::max(0.0, c[0] * factor),
                      std::max(0.0, c[1] * factor),
                      std::max(0.0, c[2] * factor));
}

namespace {

// One output tensor (or a channel slice of it). Outputs are INT8 or INT16 depending on
// the compile options (accuracy_level 2 / int16_priority and split part2 heads give INT16),
// so every read goes through at(), which picks the element type from the tensor dtype.
struct HeadView {
    const uint8_t* base;
    bsnn_tensor_dtype dtype;
    int pitch;                 // padded channel stride of one pixel, in elements
    int out_w, out_h;
    std::vector<float> scales; // per-channel dequant scales
    int channel_offset;        // first channel of this view inside the tensor
    float scale(int c) const { return BSNN_MODEL::ScaleAt(scales, channel_offset + c); }
    // Dequantized value of channel c (relative to channel_offset) at pixel idx.
    float at(int idx, int c) const
    {
        const size_t e = static_cast<size_t>(idx) * pitch + channel_offset + c;
        float q;
        switch (dtype) {
        case BSNN_TENSOR_INT16:  q = reinterpret_cast<const int16_t*>(base)[e]; break;
        case BSNN_TENSOR_UINT16: q = reinterpret_cast<const uint16_t*>(base)[e]; break;
        case BSNN_TENSOR_UINT8:  q = base[e]; break;
        default:                 q = reinterpret_cast<const int8_t*>(base)[e]; break;
        }
        return q * scale(c);
    }
};

HeadView make_view(const BSNN_MODEL& model, int k, int channel_offset = 0)
{
    const bsnn_tensor_attr_t& a = model.GetOutputAttrs()[k];
    HeadView v;
    v.base = model.OutputVa(k);
    v.dtype = a.dtype;
    v.out_w = a.dims[1];
    v.out_h = a.dims[2];
    v.pitch = static_cast<int>(tensor_pixel_pitch(a));
    v.scales = BSNN_MODEL::QuantScales(a);
    v.channel_offset = channel_offset;
    return v;
}

// Decode one stride level. reg / cls may live in the same tensor (fused) or in two.
void decode_level(const HeadView& reg, int reg_channels, const HeadView& cls, int num_classes,
                  int img_w, std::vector<ObjInfo>& out)
{
    const int reg_max = reg_channels / 4;
    const int stride = img_w / reg.out_w;
    const float conf_thr = CONF_THRESHOLD;
    std::vector<float> bins(reg_max);
    float dist[4];
    for (int idx = 0; idx < reg.out_w * reg.out_h; ++idx) {
        int best_c = 0;
        float best = cls.at(idx, 0);
        for (int c = 1; c < num_classes; ++c) {
            const float v = cls.at(idx, c);
            if (v > best) { best = v; best_c = c; }
        }
        const float conf = sigmoid(best);
        if (!(conf > conf_thr)) {
            continue;
        }
        for (int side = 0; side < 4; ++side) {
            float mx = -INFINITY;
            for (int b = 0; b < reg_max; ++b) {
                bins[b] = reg.at(idx, side * reg_max + b);
                mx = std::max(mx, bins[b]);
            }
            float sum = 0.f;
            for (int b = 0; b < reg_max; ++b) { bins[b] = std::exp(bins[b] - mx); sum += bins[b]; }
            float d = 0.f;
            for (int b = 0; b < reg_max; ++b) { d += (bins[b] / sum) * b; }
            dist[side] = d;
        }
        const float gx = (idx % reg.out_w) + 0.5f;
        const float gy = (idx / reg.out_w) + 0.5f;
        ObjInfo o;
        o.x1 = (gx - dist[0]) * stride;
        o.y1 = (gy - dist[1]) * stride;
        o.x2 = (gx + dist[2]) * stride;
        o.y2 = (gy + dist[3]) * stride;
        o.score = conf;
        o.classId = best_c;  // 0-based here; shifted to 1-based at the end
        o.area = 0.f;
        out.push_back(o);
    }
}

float iou(const ObjInfo& a, const ObjInfo& b)
{
    const float iw = std::max(0.f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float ih = std::max(0.f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float inter = iw * ih;
    const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-9f);
}

// Class-aware greedy NMS, highest score first (stable for ties).
std::vector<ObjInfo> nms(std::vector<ObjInfo>& cand)
{
    std::vector<size_t> order(cand.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return cand[a].score > cand[b].score; });
    if (order.size() > MAX_NMS) {
        order.resize(MAX_NMS);
    }
    std::vector<ObjInfo> kept;
    std::vector<bool> removed(order.size(), false);
    for (size_t i = 0; i < order.size() && kept.size() < MAX_DET; ++i) {
        if (removed[i]) continue;
        const ObjInfo& a = cand[order[i]];
        kept.push_back(a);
        for (size_t j = i + 1; j < order.size(); ++j) {
            if (!removed[j] && cand[order[j]].classId == a.classId && iou(a, cand[order[j]]) > NMS_THRESHOLD) {
                removed[j] = true;
            }
        }
    }
    return kept;
}

}  // namespace

std::vector<float> dequant_output_hwc(const BSNN_MODEL& model, int k, int& h, int& w, int& c)
{
    const bsnn_tensor_attr_t& a = model.GetOutputAttrs()[k];
    const HeadView v = make_view(model, k);
    c = a.dims[0];
    w = v.out_w;
    h = v.out_h;
    std::vector<float> out(static_cast<size_t>(h) * w * c);
    for (int idx = 0; idx < h * w; ++idx) {
        for (int ch = 0; ch < c; ++ch) {
            out[static_cast<size_t>(idx) * c + ch] = v.at(idx, ch);
        }
    }
    return out;
}

void yolo_det_postprocess(const BSNN_MODEL& model, int orig_w, int orig_h,
                          std::vector<ObjInfo> &det_objs, bool fused_output)
{
    det_objs.clear();
    // Strides are relative to the letterbox canvas, not the model input: part2 of a split
    // model takes feature maps, so its input width is a channel count.
    const int img_w = IMG_WIDTH;
    std::vector<ObjInfo> cand;
    cand.reserve(1024);
    const int n_out = static_cast<int>(model.GetOutputTensorCount());
    if (fused_output) {
        // one tensor per level: [4*reg_max DFL logits | NUM_CLASSES class logits]
        for (int k = 0; k < n_out; ++k) {
            const int channels = model.GetOutputAttrs()[k].dims[0];
            const int reg_channels = channels - NUM_CLASSES;
            if (reg_channels <= 0 || reg_channels % 4 != 0) {
                std::cerr << "Unexpected channel layout for head " << k << " (channels=" << channels << ")" << std::endl;
                continue;
            }
            decode_level(make_view(model, k, 0), reg_channels, make_view(model, k, reg_channels),
                         NUM_CLASSES, img_w, cand);
        }
    } else {
        // legacy layout: (reg, cls) tensor pairs per level
        for (int k = 0; k + 1 < n_out; k += 2) {
            decode_level(make_view(model, k), model.GetOutputAttrs()[k].dims[0], make_view(model, k + 1),
                         model.GetOutputAttrs()[k + 1].dims[0], img_w, cand);
        }
    }
    det_objs = nms(cand);
    // undo letterbox, clip to the original image, 1-based class ids for coco_classes
    const Letterbox lb = letterbox_params(orig_w, orig_h);
    for (ObjInfo& o : det_objs) {
        o.x1 = std::min(std::max((o.x1 - lb.left) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_w));
        o.x2 = std::min(std::max((o.x2 - lb.left) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_w));
        o.y1 = std::min(std::max((o.y1 - lb.top) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_h));
        o.y2 = std::min(std::max((o.y2 - lb.top) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_h));
        o.classId += 1;
    }
}

void draw_bboxes(cv::Mat& img, const std::vector<ObjInfo>& result)
{
    for (size_t i = 0; i < result.size(); i++)
    {
        int cls_id = std::min<int>(coco_classes.size() - 1, std::max(0, result[i].classId));
        std::string cls_name = coco_classes[cls_id];
        std::string confidence = std::to_string(result[i].score).substr(0, 4);
        int x1 = static_cast<int>(result[i].x1);
        int y1 = static_cast<int>(result[i].y1);
        int x2 = static_cast<int>(result[i].x2);
        int y2 = static_cast<int>(result[i].y2);
        cv::Scalar color = darker(coco_colors[cls_id]);
        cv::rectangle(img, cv::Rect(cv::Point2i(x1, y1), cv::Point2i(x2, y2)), color, 1);
        string label = cls_name + " " + confidence;
        cv::putText(img, label, cv::Point2i(x1 + 10, y1 - 10), cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv::LINE_AA);
    }
}

void yolo_cls_postprocess(const BSNN_MODEL& model, std::vector<std::pair<int, float>>& top5)
{
    top5.clear();
    int h = 0, w = 0, c = 0;
    const std::vector<float> logits = dequant_output_hwc(model, 0, h, w, c);
    if (logits.empty()) return;
    float mx = *std::max_element(logits.begin(), logits.end());
    std::vector<float> probs(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(logits[i] - mx);
        sum += probs[i];
    }
    std::vector<int> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    const size_t k = std::min<size_t>(5, idx.size());
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return probs[a] > probs[b]; });
    for (size_t i = 0; i < k; ++i) {
        top5.emplace_back(idx[i], static_cast<float>(probs[idx[i]] / sum));
    }
}

void yolo_seg_postprocess(const BSNN_MODEL& model, int orig_w, int orig_h,
                          std::vector<ObjInfo>& result, std::vector<cv::Mat>& masks)
{
    result.clear();
    masks.clear();
    const int img_w = IMG_WIDTH;  // letterbox canvas (see yolo_det_postprocess)
    std::vector<int> det_ids, mc_ids;
    int proto_id = -1;
    for (int k = 0; k < static_cast<int>(model.GetOutputTensorCount()); ++k) {
        const auto& a = model.GetOutputAttrs()[k];
        if (a.dims[0] == 32 && a.dims[1] == 160 && a.dims[2] == 160) proto_id = k;
        else if (a.dims[0] == 32) mc_ids.push_back(k);
        else det_ids.push_back(k);
    }
    auto by_w = [&](int a, int b) { return model.GetOutputAttrs()[a].dims[1] > model.GetOutputAttrs()[b].dims[1]; };
    std::sort(det_ids.begin(), det_ids.end(), by_w);
    std::sort(mc_ids.begin(), mc_ids.end(), by_w);
    if (det_ids.size() != 3 || mc_ids.size() != 3 || proto_id < 0) return;

    struct SegCand { ObjInfo box; float coeff[32]; };
    std::vector<SegCand> cands;
    for (int lvl = 0; lvl < 3; ++lvl) {
        const HeadView dv = make_view(model, det_ids[lvl], 0);
        const HeadView cv = make_view(model, det_ids[lvl], 64);
        const HeadView mv = make_view(model, mc_ids[lvl], 0);
        const int stride = img_w / dv.out_w;
        float bins[16], dist[4];
        for (int idx = 0; idx < dv.out_w * dv.out_h; ++idx) {
            int best_c = 0;
            float best = cv.at(idx, 0);
            for (int c = 1; c < NUM_CLASSES; ++c) {
                float v = cv.at(idx, c);
                if (v > best) { best = v; best_c = c; }
            }
            float conf = sigmoid(best);
            if (!(conf > CONF_THRESHOLD)) continue;
            for (int s = 0; s < 4; ++s) {
                float mx = -INFINITY, sum = 0.f;
                for (int b = 0; b < 16; ++b) { bins[b] = dv.at(idx, s * 16 + b); mx = std::max(mx, bins[b]); }
                for (int b = 0; b < 16; ++b) { bins[b] = std::exp(bins[b] - mx); sum += bins[b]; }
                float d = 0.f;
                for (int b = 0; b < 16; ++b) d += (bins[b] / sum) * b;
                dist[s] = d;
            }
            const float gx = (idx % dv.out_w) + 0.5f, gy = (idx / dv.out_w) + 0.5f;
            SegCand sc;
            sc.box.x1 = (gx - dist[0]) * stride; sc.box.y1 = (gy - dist[1]) * stride;
            sc.box.x2 = (gx + dist[2]) * stride; sc.box.y2 = (gy + dist[3]) * stride;
            sc.box.score = conf; sc.box.classId = best_c; sc.box.area = 0.f;
            for (int m = 0; m < 32; ++m) sc.coeff[m] = mv.at(idx, m);
            cands.push_back(sc);
        }
    }
    std::vector<size_t> order(cands.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cands[a].box.score > cands[b].box.score; });
    std::vector<bool> rem(order.size(), false);
    std::vector<SegCand> kept;
    for (size_t i = 0; i < order.size() && kept.size() < MAX_DET; ++i) {
        if (rem[i]) continue;
        kept.push_back(cands[order[i]]);
        for (size_t j = i + 1; j < order.size(); ++j) {
            if (!rem[j] && cands[order[j]].box.classId == cands[order[i]].box.classId &&
                iou(cands[order[i]].box, cands[order[j]].box) > NMS_THRESHOLD) rem[j] = true;
        }
    }
    int ph = 0, pw = 0, pc = 0;
    const std::vector<float> proto = dequant_output_hwc(model, proto_id, ph, pw, pc);
    const Letterbox lb = letterbox_params(orig_w, orig_h);
    const int pt = lb.top / 4, pb = 160 - lb.bottom / 4, pl = lb.left / 4, pr = 160 - lb.right / 4;
    for (auto& k : kept) {
        k.box.x1 = std::min(std::max((k.box.x1 - lb.left) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_w));
        k.box.x2 = std::min(std::max((k.box.x2 - lb.left) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_w));
        k.box.y1 = std::min(std::max((k.box.y1 - lb.top) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_h));
        k.box.y2 = std::min(std::max((k.box.y2 - lb.top) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_h));
        k.box.classId += 1;
        result.push_back(k.box);
        cv::Mat m160(160, 160, CV_32F);
        for (int idx = 0; idx < 160 * 160; ++idx) {
            float s = 0.f;
            for (int c = 0; c < 32; ++c) s += proto[idx * 32 + c] * k.coeff[c];
            m160.at<float>(idx / 160, idx % 160) = sigmoid(s);
        }
        cv::Mat mcrop = m160(cv::Rect(pl, pt, pr - pl, pb - pt)), morig;
        cv::resize(mcrop, morig, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_LINEAR);
        cv::Mat bin = cv::Mat::zeros(orig_h, orig_w, CV_8U);
        int x1 = static_cast<int>(k.box.x1), y1 = static_cast<int>(k.box.y1);
        int x2 = static_cast<int>(k.box.x2), y2 = static_cast<int>(k.box.y2);
        if (x2 > x1 && y2 > y1) {
            cv::Mat roi = morig(cv::Rect(x1, y1, x2 - x1, y2 - y1)) > 0.5f;
            roi.copyTo(bin(cv::Rect(x1, y1, x2 - x1, y2 - y1)));
        }
        masks.push_back(bin);
    }
}

void yolo_pose_postprocess(const BSNN_MODEL& model, int orig_w, int orig_h,
                           std::vector<ObjInfo>& result, std::vector<std::vector<float>>& kpts)
{
    result.clear();
    kpts.clear();
    const int img_w = IMG_WIDTH;  // letterbox canvas (see yolo_det_postprocess)
    std::vector<int> det_ids, kpt_ids;
    for (int k = 0; k < static_cast<int>(model.GetOutputTensorCount()); ++k) {
        if (model.GetOutputAttrs()[k].dims[0] == 51) kpt_ids.push_back(k);
        else det_ids.push_back(k);
    }
    auto by_w = [&](int a, int b) { return model.GetOutputAttrs()[a].dims[1] > model.GetOutputAttrs()[b].dims[1]; };
    std::sort(det_ids.begin(), det_ids.end(), by_w);
    std::sort(kpt_ids.begin(), kpt_ids.end(), by_w);
    if (det_ids.size() != 3 || kpt_ids.size() != 3) return;

    struct PoseCand { ObjInfo box; std::vector<float> kp; };
    std::vector<PoseCand> cands;
    for (int lvl = 0; lvl < 3; ++lvl) {
        const HeadView dv = make_view(model, det_ids[lvl], 0);
        const HeadView cv = make_view(model, det_ids[lvl], 64);
        const HeadView kv = make_view(model, kpt_ids[lvl], 0);
        const int stride = img_w / dv.out_w;
        float bins[16], dist[4];
        for (int idx = 0; idx < dv.out_w * dv.out_h; ++idx) {
            float conf = sigmoid(cv.at(idx, 0));
            if (!(conf > CONF_THRESHOLD)) continue;
            for (int s = 0; s < 4; ++s) {
                float mx = -INFINITY, sum = 0.f;
                for (int b = 0; b < 16; ++b) { bins[b] = dv.at(idx, s * 16 + b); mx = std::max(mx, bins[b]); }
                for (int b = 0; b < 16; ++b) { bins[b] = std::exp(bins[b] - mx); sum += bins[b]; }
                float d = 0.f;
                for (int b = 0; b < 16; ++b) d += (bins[b] / sum) * b;
                dist[s] = d;
            }
            const float gx = static_cast<float>(idx % dv.out_w), gy = static_cast<float>(idx / dv.out_w);
            PoseCand pc;
            pc.box.x1 = (gx + 0.5f - dist[0]) * stride; pc.box.y1 = (gy + 0.5f - dist[1]) * stride;
            pc.box.x2 = (gx + 0.5f + dist[2]) * stride; pc.box.y2 = (gy + 0.5f + dist[3]) * stride;
            pc.box.score = conf; pc.box.classId = 0; pc.box.area = 0.f;
            pc.kp.resize(51);
            for (int p = 0; p < 17; ++p) {
                pc.kp[p * 3 + 0] = (kv.at(idx, p * 3 + 0) * 2.0f + gx) * stride;
                pc.kp[p * 3 + 1] = (kv.at(idx, p * 3 + 1) * 2.0f + gy) * stride;
                pc.kp[p * 3 + 2] = sigmoid(kv.at(idx, p * 3 + 2));
            }
            cands.push_back(std::move(pc));
        }
    }
    std::vector<size_t> order(cands.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cands[a].box.score > cands[b].box.score; });
    std::vector<bool> rem(order.size(), false);
    const Letterbox lb = letterbox_params(orig_w, orig_h);
    for (size_t i = 0; i < order.size() && result.size() < MAX_DET; ++i) {
        if (rem[i]) continue;
        PoseCand k = cands[order[i]];
        k.box.x1 = std::min(std::max((k.box.x1 - lb.left) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_w));
        k.box.x2 = std::min(std::max((k.box.x2 - lb.left) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_w));
        k.box.y1 = std::min(std::max((k.box.y1 - lb.top) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_h));
        k.box.y2 = std::min(std::max((k.box.y2 - lb.top) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_h));
        k.box.classId = 1;
        for (int p = 0; p < 17; ++p) {
            k.kp[p * 3 + 0] = std::min(std::max((k.kp[p * 3 + 0] - lb.left) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_w));
            k.kp[p * 3 + 1] = std::min(std::max((k.kp[p * 3 + 1] - lb.top) / static_cast<float>(lb.r), 0.f), static_cast<float>(orig_h));
        }
        result.push_back(k.box);
        kpts.push_back(std::move(k.kp));
        for (size_t j = i + 1; j < order.size(); ++j) {
            if (!rem[j] && iou(cands[order[i]].box, cands[order[j]].box) > NMS_THRESHOLD) rem[j] = true;
        }
    }
}

void draw_seg(cv::Mat& img, const std::vector<ObjInfo>& result, const std::vector<cv::Mat>& masks)
{
    for (size_t i = 0; i < result.size() && i < masks.size(); ++i) {
        int cls_id = std::min<int>(coco_classes.size() - 1, std::max(0, result[i].classId));
        cv::Scalar color = darker(coco_colors[cls_id]);
        cv::Mat colored(img.size(), CV_8UC3, color);
        cv::Mat blended;
        cv::addWeighted(img, 0.5, colored, 0.5, 0.0, blended);
        blended.copyTo(img, masks[i]);
    }
    draw_bboxes(img, result);
}

void draw_pose(cv::Mat& img, const std::vector<ObjInfo>& result, const std::vector<std::vector<float>>& kpts)
{
    static const int skel[19][2] = {
        {15,13},{13,11},{16,14},{14,12},{11,12},{5,11},{6,12},{5,6},{5,7},{6,8},
        {7,9},{8,10},{1,2},{0,1},{0,2},{1,3},{2,4},{3,5},{4,6}
    };
    draw_bboxes(img, result);
    for (const auto& kp : kpts) {
        for (auto& e : skel) {
            if (kp[e[0]*3+2] > 0.5f && kp[e[1]*3+2] > 0.5f)
                cv::line(img, cv::Point(kp[e[0]*3], kp[e[0]*3+1]), cv::Point(kp[e[1]*3], kp[e[1]*3+1]), cv::Scalar(255,128,0), 2);
        }
        for (int p = 0; p < 17; ++p) {
            if (kp[p*3+2] > 0.5f) cv::circle(img, cv::Point(kp[p*3], kp[p*3+1]), 3, cv::Scalar(0,0,255), -1);
        }
    }
}
