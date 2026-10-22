#ifndef COMMON_H
#define COMMON_H

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>

// Định nghĩa giới hạn cấp phát tĩnh cho C thuần 
#define MAX_KEYPOINTS 5000   // Số lượng điểm đặc trưng tối đa mỗi ảnh
#define DESC_LENGTH 32       // Chiều dài descriptor nhị phân (32 bytes = 256 bits, ví dụ ORB/BRIEF)
#define MAX_MATCHES 5000     // Số cặp ghép tối đa

// Cấu trúc lưu trữ một điểm đặc trưng (Keypoint)
typedef struct {
    float x;
    float y;
    float response; // Độ mạnh của điểm (ví dụ: điểm Harris hoặc FAST)
} Keypoint;

// Cấu trúc lưu trữ một cặp điểm khớp nhau (Match)
typedef struct {
    int queryIdx;   // Chỉ số của điểm trong mảng Keypoint ảnh A
    int trainIdx;   // Chỉ số của điểm trong mảng Keypoint ảnh B
    float distance; // Khoảng cách Hamming giữa 2 điểm
} Match;

#endif // COMMON_H