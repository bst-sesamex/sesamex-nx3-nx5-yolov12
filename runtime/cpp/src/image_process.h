#ifndef __IMAGE_PROCESS_H__
#define __IMAGE_PROCESS_H__
#include <opencv2/opencv.hpp>
#include "zutils.h"
#include <thread>
#include "bsnn.h"
#include "bsnn_model_load.h"

#define  IMG_WIDTH          640
#define  IMG_HEIGHT         640
#define  NUM_CLASSES        80
#define CONF_THRESHOLD      0.25f
#define NMS_THRESHOLD       0.45f
#define MAX_DET             300
#define MAX_NMS             30000

// Letterbox geometry; mirrors letterbox_params() in runtime/python/yolo_det_process.py.
struct Letterbox {
    double r;
    int new_w, new_h;
    int top, bottom, left, right;
};
Letterbox letterbox_params(int src_w, int src_h);

// preprocess: BGR image -> letterboxed 640x640 BGR (caller converts to RGB CHW)
void preprocess(const cv::Mat& src, cv::Mat& dst);
void preprocess_cls(const cv::Mat& src, cv::Mat& dst, int size = 224);

// postprocess of detection. Boxes are returned in original-image pixels,
// classId is 1-based (index into coco_classes, 0 = background).
void yolo_det_postprocess(const BSNN_MODEL& model, int orig_w, int orig_h,
                          std::vector<ObjInfo> &result, bool fused_output = true);

void yolo_seg_postprocess(const BSNN_MODEL& model, int orig_w, int orig_h,
                          std::vector<ObjInfo>& result, std::vector<cv::Mat>& masks);

void yolo_pose_postprocess(const BSNN_MODEL& model, int orig_w, int orig_h,
                           std::vector<ObjInfo>& result, std::vector<std::vector<float>>& kpts);

void yolo_cls_postprocess(const BSNN_MODEL& model, std::vector<std::pair<int, float>>& top5);

// Tensor element size (1 for INT8/UINT8, 2 for INT16/UINT16) and per-pixel channel
// stride in elements (channels are innermost and may be padded).
size_t tensor_elem_bytes(const bsnn_tensor_attr_t& a);
size_t tensor_pixel_pitch(const bsnn_tensor_attr_t& a);
// Dequantized output k as HxWxC float (logical channels, padding dropped).
std::vector<float> dequant_output_hwc(const BSNN_MODEL& model, int k, int& h, int& w, int& c);

// function of plot boxes (boxes already in original-image pixels)
void draw_bboxes(cv::Mat& img, const std::vector<ObjInfo>& result);
void draw_seg(cv::Mat& img, const std::vector<ObjInfo>& result, const std::vector<cv::Mat>& masks);
void draw_pose(cv::Mat& img, const std::vector<ObjInfo>& result, const std::vector<std::vector<float>>& kpts);
#endif
