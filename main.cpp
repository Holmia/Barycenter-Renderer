#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "OBJ_Loader.h"
#include "Shader.hpp"
#include "Texture.hpp"
#include "Triangle.hpp"
#include "global.hpp"
#include "rasterizer.hpp"

namespace fs = std::filesystem;

// The view matrix moves the whole world opposite to the camera,
// so later projection can assume the camera sits at the origin.
Eigen::Matrix4f get_view_matrix(Eigen::Vector3f eye_pos)
{
    Eigen::Matrix4f view = Eigen::Matrix4f::Identity();

    Eigen::Matrix4f translate;
    translate << 1, 0, 0, -eye_pos[0],
                 0, 1, 0, -eye_pos[1],
                 0, 0, 1, -eye_pos[2],
                 0, 0, 0, 1;

    view = translate * view;

    return view;
}

Eigen::Matrix4f get_model_matrix(float angle)
{
    Eigen::Matrix4f rotation;
    angle = angle * MY_PI / 180.0f;
    rotation << std::cos(angle), 0, std::sin(angle), 0,
                0, 1, 0, 0,
                -std::sin(angle), 0, std::cos(angle), 0,
                0, 0, 0, 1;

    Eigen::Matrix4f scale;
    scale << 2.5f, 0, 0, 0,
             0, 2.5f, 0, 0,
             0, 0, 2.5f, 0,
             0, 0, 0, 1;

    Eigen::Matrix4f translate = Eigen::Matrix4f::Identity();
    return translate * rotation * scale;
}

// Build a standard perspective projection matrix.
// Points will enter clip space first, then homogeneous division maps them to NDC.
Eigen::Matrix4f get_projection_matrix(float eye_fov, float aspect_ratio, float zNear, float zFar)
{
    Eigen::Matrix4f projection = Eigen::Matrix4f::Identity();

    float fov_rad = eye_fov * MY_PI / 180.0f;
    float tan_half = std::tan(fov_rad / 2.0f);
    float focal = 1.0f / tan_half;
    projection(0, 0) = focal / aspect_ratio;
    projection(1, 1) = focal;
    projection(2, 2) = -(zFar + zNear) / (zFar - zNear);
    projection(2, 3) = -2.0f * zFar * zNear / (zFar - zNear);
    projection(3, 2) = -1.0f;
    projection(3, 3) = 0.0f;
    return projection;
}

// The current vertex shader is a pass-through.
// Keeping it separate makes the vertex stage independent from rasterization.
Eigen::Vector3f vertex_shader(const vertex_shader_payload& payload)
{
    return payload.position;
}

// Map normals from [-1, 1] into [0, 255] so we can visualize their directions directly.
Eigen::Vector3f normal_fragment_shader(const fragment_shader_payload& payload)
{
    Eigen::Vector3f normal = payload.normal.normalized();
    Eigen::Vector3f color = (normal + Eigen::Vector3f::Ones()) * 0.5f;
    return color * 255.0f;
}

struct light
{
    Eigen::Vector3f position;
    Eigen::Vector3f intensity;
};

namespace
{
constexpr float kShininess = 150.0f;
const Eigen::Vector3f kAmbientReflectance{0.005f, 0.005f, 0.005f};
const Eigen::Vector3f kSpecularReflectance{0.7937f, 0.7937f, 0.7937f};
const Eigen::Vector3f kAmbientLightIntensity{10.0f, 10.0f, 10.0f};
const Eigen::Vector3f kEyePos{0.0f, 0.0f, 10.0f};

std::vector<light> build_lights()
{
    return {
        {{20.0f, 20.0f, 20.0f}, {500.0f, 500.0f, 500.0f}},
        {{-20.0f, 20.0f, 0.0f}, {500.0f, 500.0f, 500.0f}},
    };
}

// Final frame-buffer colors should stay within 0~255.
Eigen::Vector3f clamp_to_rgb(const Eigen::Vector3f& color)
{
    return color.cwiseMax(Eigen::Vector3f::Zero()).cwiseMin(Eigen::Vector3f::Constant(255.0f));
}

// Centralized Blinn-Phong lighting shared by several fragment shaders.
// kd: diffuse color, normal: current fragment normal, point: fragment position in view space.
Eigen::Vector3f shade_blinn_phong(const Eigen::Vector3f& kd, const Eigen::Vector3f& normal, const Eigen::Vector3f& point)
{
    Eigen::Vector3f n = normal.normalized();
    Eigen::Vector3f result_color = kAmbientReflectance.cwiseProduct(kAmbientLightIntensity);

    for (const auto& lit : build_lights())
    {
        Eigen::Vector3f light_dir = lit.position - point;
        float r2 = std::max(light_dir.squaredNorm(), 1e-4f);
        light_dir.normalize();

        Eigen::Vector3f view_dir = (kEyePos - point).normalized();
        Eigen::Vector3f half_dir = (light_dir + view_dir).normalized();
        Eigen::Vector3f irradiance = lit.intensity / r2;

        float n_dot_l = std::max(0.0f, n.dot(light_dir));
        float n_dot_h = std::max(0.0f, n.dot(half_dir));

        Eigen::Vector3f diffuse = kd.cwiseProduct(irradiance) * n_dot_l;
        Eigen::Vector3f specular = kSpecularReflectance.cwiseProduct(irradiance) * std::pow(n_dot_h, kShininess);
        result_color += diffuse + specular;
    }

    return clamp_to_rgb(result_color * 255.0f);
}

// The height map is still just a texture; here we approximate height by the RGB vector length.
float sample_height(const Texture* texture, float u, float v)
{
    if (texture == nullptr)
    {
        return 0.0f;
    }

    return texture->getColor(u, v).norm();
}

// TBN = Tangent / Bitangent / Normal.
// It converts a normal perturbation from tangent space back into view space.
Eigen::Matrix3f build_tbn(const Eigen::Vector3f& normal)
{
    Eigen::Vector3f n = normal.normalized();
    float x = n.x();
    float y = n.y();
    float z = n.z();
    float xz_len = std::sqrt(x * x + z * z);

    Eigen::Vector3f t;
    if (xz_len < 1e-6f)
    {
        t = Eigen::Vector3f(1.0f, 0.0f, 0.0f);
    }
    else
    {
        t = Eigen::Vector3f(x * y / xz_len, xz_len, z * y / xz_len).normalized();
    }

    Eigen::Vector3f b = n.cross(t).normalized();

    Eigen::Matrix3f tbn;
    tbn.col(0) = t;
    tbn.col(1) = b;
    tbn.col(2) = n;
    return tbn;
}

// Shared core for bump/displacement mapping:
// estimate local slope from neighboring texels and convert it with the TBN basis.
Eigen::Vector3f perturb_normal(const fragment_shader_payload& payload, float kh, float kn)
{
    if (payload.texture == nullptr || payload.texture->width <= 0 || payload.texture->height <= 0)
    {
        return payload.normal.normalized();
    }

    const Eigen::Vector3f n = payload.normal.normalized();
    const Eigen::Matrix3f tbn = build_tbn(n);
    const float w = static_cast<float>(payload.texture->width);
    const float h = static_cast<float>(payload.texture->height);
    const float u = payload.tex_coords.x();
    const float v = payload.tex_coords.y();

    const float dU = kh * kn * (sample_height(payload.texture, u + 1.0f / w, v) - sample_height(payload.texture, u, v));
    const float dV = kh * kn * (sample_height(payload.texture, u, v + 1.0f / h) - sample_height(payload.texture, u, v));
    const Eigen::Vector3f local_normal(-dU, -dV, 1.0f);

    return (tbn * local_normal).normalized();
}

// Try several candidate roots so assets can be found from either source or build directories.
fs::path resolve_existing_path(const std::vector<fs::path>& candidates)
{
    for (const auto& candidate : candidates)
    {
        if (fs::exists(candidate))
        {
            return fs::canonical(candidate);
        }
    }

    throw std::runtime_error("Failed to locate required asset path.");
}

// One full CPU rendering pass:
// clear -> set matrices -> draw -> convert frame buffer into an OpenCV image.
cv::Mat render_to_mat(rst::rasterizer& rasterizer, std::vector<Triangle*>& triangles,
                      const Eigen::Vector3f& eye_pos, float angle)
{
    rasterizer.clear(rst::Buffers::Color | rst::Buffers::Depth);
    rasterizer.set_model(get_model_matrix(angle));
    rasterizer.set_view(get_view_matrix(eye_pos));
    rasterizer.set_projection(get_projection_matrix(45.0f, 1.0f, 0.1f, 50.0f));
    rasterizer.draw(triangles);

    cv::Mat image(700, 700, CV_32FC3, rasterizer.frame_buffer().data());
    image.convertTo(image, CV_8UC3, 1.0f);
    cv::cvtColor(image, image, cv::COLOR_RGB2BGR);
    return image;
}
} // namespace

// The only difference from phong shading is where kd comes from:
// texture shader samples kd from the texture, while phong uses the triangle color.
Eigen::Vector3f texture_fragment_shader(const fragment_shader_payload& payload)
{
    Eigen::Vector3f kd = payload.texture
        ? payload.texture->getColor(payload.tex_coords.x(), payload.tex_coords.y()) / 255.0f
        : payload.color;

    return shade_blinn_phong(kd, payload.normal, payload.view_pos);
}

Eigen::Vector3f phong_fragment_shader(const fragment_shader_payload& payload)
{
    return shade_blinn_phong(payload.color, payload.normal, payload.view_pos);
}

Eigen::Vector3f displacement_fragment_shader(const fragment_shader_payload& payload)
{
    constexpr float kh = 0.2f;
    constexpr float kn = 0.1f;

    Eigen::Vector3f base_normal = payload.normal.normalized();
    Eigen::Vector3f displaced_point = payload.view_pos;

    // Displacement mapping changes not only the normal but also the shading point itself.
    if (payload.texture != nullptr)
    {
        displaced_point += kn * base_normal * sample_height(payload.texture, payload.tex_coords.x(), payload.tex_coords.y());
    }

    Eigen::Vector3f displaced_normal = perturb_normal(payload, kh, kn);
    return shade_blinn_phong(payload.color, displaced_normal, displaced_point);
}

Eigen::Vector3f bump_fragment_shader(const fragment_shader_payload& payload)
{
    constexpr float kh = 0.2f;
    constexpr float kn = 0.1f;

    // Bump mapping changes only the shading normal, not the actual geometric position.
    Eigen::Vector3f bumped_normal = perturb_normal(payload, kh, kn);
    return (bumped_normal + Eigen::Vector3f::Ones()) * 0.5f * 255.0f;
}

int main(int argc, const char** argv)
{
    try
    {
        // unique_ptr owns triangle memory; triangle_list is only a raw-pointer view for the rasterizer.
        std::vector<std::unique_ptr<Triangle>> triangle_storage;
        std::vector<Triangle*> triangle_list;

        float angle = 140.0f;
        bool command_line = false;
        std::string filename = "output.png";

        fs::path model_dir = resolve_existing_path({
            fs::path("models/spot"),
            fs::path("../models/spot"),
            fs::path("../../models/spot"),
        });
        fs::path obj_file = model_dir / "spot_triangulated_good.obj";
        fs::path color_texture_file = model_dir / "spot_texture.png";
        fs::path height_texture_file = model_dir / "hmap.jpg";

        objl::Loader loader;
        if (!loader.LoadFile(obj_file.string()))
        {
            throw std::runtime_error("Failed to load obj file: " + obj_file.string());
        }

        for (const auto& mesh : loader.LoadedMeshes)
        {
            for (size_t i = 0; i + 2 < mesh.Vertices.size(); i += 3)
            {
                // The OBJ loader already gives triangle vertices, so we pack each group of 3 into Triangle.
                auto triangle = std::make_unique<Triangle>();
                for (int j = 0; j < 3; ++j)
                {
                    const auto& vertex = mesh.Vertices[i + j];
                    triangle->setVertex(j, Eigen::Vector4f(vertex.Position.X, vertex.Position.Y, vertex.Position.Z, 1.0f));
                    triangle->setNormal(j, Eigen::Vector3f(vertex.Normal.X, vertex.Normal.Y, vertex.Normal.Z));
                    triangle->setTexCoord(j, Eigen::Vector2f(vertex.TextureCoordinate.X, vertex.TextureCoordinate.Y));
                }

                triangle_list.push_back(triangle.get());
                triangle_storage.push_back(std::move(triangle));
            }
        }

        rst::rasterizer rasterizer(700, 700);
        // Bind the height map by default so bump/displacement modes can reuse it directly.
        rasterizer.set_texture(Texture(height_texture_file.string()));

        std::function<Eigen::Vector3f(fragment_shader_payload)> active_shader = phong_fragment_shader;

        if (argc >= 2)
        {
            command_line = true;
            filename = std::string(argv[1]);

            // The second command-line argument switches shaders so their visual differences are easy to compare.
            if (argc == 3 && std::string(argv[2]) == "texture")
            {
                std::cout << "Rasterizing using the texture shader\n";
                active_shader = texture_fragment_shader;
                rasterizer.set_texture(Texture(color_texture_file.string()));
            }
            else if (argc == 3 && std::string(argv[2]) == "normal")
            {
                std::cout << "Rasterizing using the normal shader\n";
                active_shader = normal_fragment_shader;
            }
            else if (argc == 3 && std::string(argv[2]) == "phong")
            {
                std::cout << "Rasterizing using the phong shader\n";
                active_shader = phong_fragment_shader;
            }
            else if (argc == 3 && std::string(argv[2]) == "bump")
            {
                std::cout << "Rasterizing using the bump shader\n";
                active_shader = bump_fragment_shader;
                rasterizer.set_texture(Texture(height_texture_file.string()));
            }
            else if (argc == 3 && std::string(argv[2]) == "displacement")
            {
                std::cout << "Rasterizing using the displacement shader\n";
                active_shader = displacement_fragment_shader;
                rasterizer.set_texture(Texture(height_texture_file.string()));
            }
        }

        Eigen::Vector3f eye_pos = {0, 0, 10};

        rasterizer.set_vertex_shader(vertex_shader);
        rasterizer.set_fragment_shader(active_shader);

        if (command_line)
        {
            cv::Mat image = render_to_mat(rasterizer, triangle_list, eye_pos, angle);
            cv::imwrite(filename, image);
            return 0;
        }

        int key = 0;
        while (key != 27)
        {
            // Interactive mode re-runs the full CPU pipeline every frame.
            cv::Mat image = render_to_mat(rasterizer, triangle_list, eye_pos, angle);
            cv::imshow("image", image);
            cv::imwrite(filename, image);
            key = cv::waitKey(10);

            if (key == 'a')
            {
                angle -= 0.1f;
            }
            else if (key == 'd')
            {
                angle += 0.1f;
            }
        }

        return 0;
    }
    catch (const std::exception& ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
