//
// Created by LEI XU on 4/27/19.
//
#include "Texture.hpp"
#include <algorithm>
#include <stdexcept>

Texture::Texture(const std::string& name)
{
    image_data = cv::imread(name, cv::IMREAD_COLOR);
    if (image_data.empty())
    {
        throw std::runtime_error("Failed to load texture: " + name);
    }

    cv::cvtColor(image_data, image_data, cv::COLOR_BGR2RGB);
    width = image_data.cols;
    height = image_data.rows;
}

Eigen::Vector3f Texture::getColor(float u, float v) const
{
    if (image_data.empty() || width <= 0 || height <= 0)
    {
        return Eigen::Vector3f::Zero();
    }

    u = std::clamp(u, 0.0f, 1.0f);
    v = std::clamp(v, 0.0f, 1.0f);

    auto u_img = u * static_cast<float>(width - 1);
    auto v_img = (1.0f - v) * static_cast<float>(height - 1);

    int x = std::clamp(static_cast<int>(u_img), 0, width - 1);
    int y = std::clamp(static_cast<int>(v_img), 0, height - 1);

    auto color = image_data.at<cv::Vec3b>(y, x);
    return Eigen::Vector3f(color[0], color[1], color[2]);
}
