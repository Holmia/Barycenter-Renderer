//
// Created by LEI XU on 4/27/19.
//

#ifndef RASTERIZER_TEXTURE_H
#define RASTERIZER_TEXTURE_H
#include "global.hpp"
#include <eigen3/Eigen/Eigen>
#include <opencv2/opencv.hpp>

class Texture
{
private:
    cv::Mat image_data;

public:
    Texture() = default;
    explicit Texture(const std::string& name);

    int width = 0;
    int height = 0;

    Eigen::Vector3f getColor(float u, float v) const;
};
#endif //RASTERIZER_TEXTURE_H
