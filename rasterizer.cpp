//
// Created by goksu on 4/6/19.
//

#include "rasterizer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/opencv.hpp>

rst::pos_buf_id rst::rasterizer::load_positions(const std::vector<Eigen::Vector3f>& positions)
{
    auto id = get_next_id();
    pos_buf.emplace(id, positions);

    return {id};
}

rst::ind_buf_id rst::rasterizer::load_indices(const std::vector<Eigen::Vector3i>& indices)
{
    auto id = get_next_id();
    ind_buf.emplace(id, indices);

    return {id};
}

rst::col_buf_id rst::rasterizer::load_colors(const std::vector<Eigen::Vector3f>& cols)
{
    auto id = get_next_id();
    col_buf.emplace(id, cols);

    return {id};
}

rst::col_buf_id rst::rasterizer::load_normals(const std::vector<Eigen::Vector3f>& normals)
{
    auto id = get_next_id();
    nor_buf.emplace(id, normals);

    normal_id = id;

    return {id};
}

// Bresenham's line drawing algorithm
void rst::rasterizer::draw_line(Eigen::Vector3f begin, Eigen::Vector3f end)
{
    auto x1 = begin.x();
    auto y1 = begin.y();
    auto x2 = end.x();
    auto y2 = end.y();

    Eigen::Vector3f line_color = {255, 255, 255};

    int x, y, dx, dy, dx1, dy1, px, py, xe, ye, i;

    dx = x2 - x1;
    dy = y2 - y1;
    dx1 = static_cast<int>(std::fabs(dx));
    dy1 = static_cast<int>(std::fabs(dy));
    px = 2 * dy1 - dx1;
    py = 2 * dx1 - dy1;

    if (dy1 <= dx1)
    {
        if (dx >= 0)
        {
            x = x1;
            y = y1;
            xe = x2;
        }
        else
        {
            x = x2;
            y = y2;
            xe = x1;
        }

        set_pixel(Eigen::Vector2i(x, y), line_color);
        for (i = 0; x < xe; i++)
        {
            x = x + 1;
            if (px < 0)
            {
                px = px + 2 * dy1;
            }
            else
            {
                if ((dx < 0 && dy < 0) || (dx > 0 && dy > 0))
                {
                    y = y + 1;
                }
                else
                {
                    y = y - 1;
                }
                px = px + 2 * (dy1 - dx1);
            }

            set_pixel(Eigen::Vector2i(x, y), line_color);
        }
    }
    else
    {
        if (dy >= 0)
        {
            x = x1;
            y = y1;
            ye = y2;
        }
        else
        {
            x = x2;
            y = y2;
            ye = y1;
        }

        set_pixel(Eigen::Vector2i(x, y), line_color);
        for (i = 0; y < ye; i++)
        {
            y = y + 1;
            if (py <= 0)
            {
                py = py + 2 * dx1;
            }
            else
            {
                if ((dx < 0 && dy < 0) || (dx > 0 && dy > 0))
                {
                    x = x + 1;
                }
                else
                {
                    x = x - 1;
                }
                py = py + 2 * (dx1 - dy1);
            }

            set_pixel(Eigen::Vector2i(x, y), line_color);
        }
    }
}

auto to_vec4(const Eigen::Vector3f& v3, float w = 1.0f)
{
    return Vector4f(v3.x(), v3.y(), v3.z(), w);
}

// Use cross-product signs to test whether the sample lies on the same side of all three edges.
static bool insideTriangle(float x, float y, const Vector4f* vertices)
{
    Eigen::Vector3f p(x, y, 1.0f);
    Eigen::Vector3f a(vertices[0].x(), vertices[0].y(), 1.0f);
    Eigen::Vector3f b(vertices[1].x(), vertices[1].y(), 1.0f);
    Eigen::Vector3f c(vertices[2].x(), vertices[2].y(), 1.0f);

    auto z1 = (b - a).cross(p - a).z();
    auto z2 = (c - b).cross(p - b).z();
    auto z3 = (a - c).cross(p - c).z();

    const bool has_neg = (z1 < 0.0f) || (z2 < 0.0f) || (z3 < 0.0f);
    const bool has_pos = (z1 > 0.0f) || (z2 > 0.0f) || (z3 > 0.0f);
    return !(has_neg && has_pos);
}

// Barycentric coordinates are later used to interpolate color, normal, UVs and view-space position.
static std::tuple<float, float, float> computeBarycentric2D(float x, float y, const Vector4f* v)
{
    float c1 = (x * (v[1].y() - v[2].y()) + (v[2].x() - v[1].x()) * y + v[1].x() * v[2].y() - v[2].x() * v[1].y()) /
               (v[0].x() * (v[1].y() - v[2].y()) + (v[2].x() - v[1].x()) * v[0].y() + v[1].x() * v[2].y() - v[2].x() * v[1].y());
    float c2 = (x * (v[2].y() - v[0].y()) + (v[0].x() - v[2].x()) * y + v[2].x() * v[0].y() - v[0].x() * v[2].y()) /
               (v[1].x() * (v[2].y() - v[0].y()) + (v[0].x() - v[2].x()) * v[1].y() + v[2].x() * v[0].y() - v[0].x() * v[2].y());
    float c3 = (x * (v[0].y() - v[1].y()) + (v[1].x() - v[0].x()) * y + v[0].x() * v[1].y() - v[1].x() * v[0].y()) /
               (v[2].x() * (v[0].y() - v[1].y()) + (v[1].x() - v[0].x()) * v[2].y() + v[0].x() * v[1].y() - v[1].x() * v[0].y());
    return {c1, c2, c3};
}

void rst::rasterizer::draw(std::vector<Triangle*>& TriangleList)
{
    float f1 = (50.0f - 0.1f) / 2.0f;
    float f2 = (50.0f + 0.1f) / 2.0f;

    // This part acts like the vertex stage:
    // model/view/projection send vertices to clip space, then viewport mapping sends them to screen space.
    Eigen::Matrix4f mvp = projection * view * model;
    Eigen::Matrix4f model_view = view * model;
    Eigen::Matrix4f inv_trans = model_view.inverse().transpose();

    for (const auto& triangle : TriangleList)
    {
        Triangle newtri = *triangle;
        std::array<Eigen::Vector4f, 3> shaded_vertices;

        for (int i = 0; i < 3; ++i)
        {
            if (vertex_shader)
            {
                // Hook for a custom vertex shader.
                vertex_shader_payload payload;
                payload.position = triangle->v[i].head<3>();
                shaded_vertices[i] = to_vec4(vertex_shader(payload), triangle->v[i].w());
            }
            else
            {
                shaded_vertices[i] = triangle->v[i];
            }
        }

        std::array<Eigen::Vector4f, 3> view_space_vertices{
            model_view * shaded_vertices[0],
            model_view * shaded_vertices[1],
            model_view * shaded_vertices[2],
        };

        std::array<Eigen::Vector3f, 3> viewspace_pos;
        std::transform(view_space_vertices.begin(), view_space_vertices.end(), viewspace_pos.begin(), [](const auto& value) {
            return value.head<3>();
        });

        Eigen::Vector4f clip_space_vertices[] = {
            mvp * shaded_vertices[0],
            mvp * shaded_vertices[1],
            mvp * shaded_vertices[2],
        };

        for (auto& vertex : clip_space_vertices)
        {
            // Homogeneous division maps clip coordinates into NDC, then viewport transform maps them to pixels.
            vertex.x() /= vertex.w();
            vertex.y() /= vertex.w();
            vertex.z() /= vertex.w();

            vertex.x() = 0.5f * width * (vertex.x() + 1.0f);
            vertex.y() = 0.5f * height * (vertex.y() + 1.0f);
            vertex.z() = vertex.z() * f1 + f2;
        }

        Eigen::Vector4f transformed_normals[] = {
            inv_trans * to_vec4(triangle->normal[0], 0.0f),
            inv_trans * to_vec4(triangle->normal[1], 0.0f),
            inv_trans * to_vec4(triangle->normal[2], 0.0f),
        };

        for (int i = 0; i < 3; ++i)
        {
            newtri.setVertex(i, clip_space_vertices[i]);
            newtri.setNormal(i, transformed_normals[i].head<3>().normalized());
        }

        newtri.setColor(0, 148.0f, 121.0f, 92.0f);
        newtri.setColor(1, 148.0f, 121.0f, 92.0f);
        newtri.setColor(2, 148.0f, 121.0f, 92.0f);

        rasterize_triangle(newtri, viewspace_pos);
    }
}

// Perspective-correct interpolation divides by the shared weight at the end.
// Without this step, textures and normals would distort under perspective projection.
static Eigen::Vector3f interpolate(float alpha, float beta, float gamma,
                                   const Eigen::Vector3f& vert1, const Eigen::Vector3f& vert2, const Eigen::Vector3f& vert3,
                                   float weight)
{
    return (alpha * vert1 + beta * vert2 + gamma * vert3) / weight;
}

static Eigen::Vector2f interpolate(float alpha, float beta, float gamma,
                                   const Eigen::Vector2f& vert1, const Eigen::Vector2f& vert2, const Eigen::Vector2f& vert3,
                                   float weight)
{
    auto u = alpha * vert1[0] + beta * vert2[0] + gamma * vert3[0];
    auto v = alpha * vert1[1] + beta * vert2[1] + gamma * vert3[1];

    u /= weight;
    v /= weight;

    return Eigen::Vector2f(u, v);
}

// Screen space rasterization
void rst::rasterizer::rasterize_triangle(const Triangle& t, const std::array<Eigen::Vector3f, 3>& view_pos)
{
    auto v = t.toVector4();

    // First compute the bounding box so we only visit pixels the triangle may actually cover.
    const int min_x = std::max(0, static_cast<int>(std::floor(std::min({v[0].x(), v[1].x(), v[2].x()}))));
    const int max_x = std::min(width - 1, static_cast<int>(std::ceil(std::max({v[0].x(), v[1].x(), v[2].x()}))));
    const int min_y = std::max(0, static_cast<int>(std::floor(std::min({v[0].y(), v[1].y(), v[2].y()}))));
    const int max_y = std::min(height - 1, static_cast<int>(std::ceil(std::max({v[0].y(), v[1].y(), v[2].y()}))));

    if (min_x > max_x || min_y > max_y)
    {
        return;
    }

    for (int x = min_x; x <= max_x; ++x)
    {
        for (int y = min_y; y <= max_y; ++y)
        {
            // Sample at the pixel center; this is the most basic single-sample rasterization strategy.
            const float sample_x = static_cast<float>(x) + 0.5f;
            const float sample_y = static_cast<float>(y) + 0.5f;
            if (!insideTriangle(sample_x, sample_y, t.v))
            {
                continue;
            }

            auto [alpha, beta, gamma] = computeBarycentric2D(sample_x, sample_y, t.v);
            float Z = 1.0f / (alpha / v[0].w() + beta / v[1].w() + gamma / v[2].w());
            float zp = alpha * v[0].z() / v[0].w() + beta * v[1].z() / v[1].w() + gamma * v[2].z() / v[2].w();
            zp *= Z;

            int index = get_index(x, y);
            // z-buffer keeps only the fragment closest to the camera at each pixel.
            if (zp >= depth_buf[index])
            {
                continue;
            }

            depth_buf[index] = zp;

            auto interpolated_color = interpolate(alpha, beta, gamma, t.color[0], t.color[1], t.color[2], Z);
            auto interpolated_normal = interpolate(alpha, beta, gamma, t.normal[0], t.normal[1], t.normal[2], Z).normalized();
            auto interpolated_texcoords = interpolate(alpha, beta, gamma, t.tex_coords[0], t.tex_coords[1], t.tex_coords[2], Z);
            auto interpolated_shadingcoords = interpolate(alpha, beta, gamma, view_pos[0], view_pos[1], view_pos[2], Z);

            fragment_shader_payload payload(interpolated_color, interpolated_normal, interpolated_texcoords, texture ? &*texture : nullptr);
            payload.view_pos = interpolated_shadingcoords;

            // Rasterization only prepares fragment inputs; final shading is delegated to the fragment shader.
            auto pixel_color = fragment_shader ? fragment_shader(payload) : interpolated_color * 255.0f;
            set_pixel(Eigen::Vector2i(x, y), pixel_color);
        }
    }
}

void rst::rasterizer::set_model(const Eigen::Matrix4f& m)
{
    model = m;
}

void rst::rasterizer::set_view(const Eigen::Matrix4f& v)
{
    view = v;
}

void rst::rasterizer::set_projection(const Eigen::Matrix4f& p)
{
    projection = p;
}

void rst::rasterizer::clear(rst::Buffers buff)
{
    if ((buff & rst::Buffers::Color) == rst::Buffers::Color)
    {
        std::fill(frame_buf.begin(), frame_buf.end(), Eigen::Vector3f{0, 0, 0});
    }
    if ((buff & rst::Buffers::Depth) == rst::Buffers::Depth)
    {
        std::fill(depth_buf.begin(), depth_buf.end(), std::numeric_limits<float>::infinity());
    }
}

rst::rasterizer::rasterizer(int w, int h) : width(w), height(h)
{
    frame_buf.resize(w * h);
    depth_buf.resize(w * h);
    texture = std::nullopt;
}

int rst::rasterizer::get_index(int x, int y)
{
    // The frame buffer is linear in memory, so this maps a 2D pixel coordinate to a 1D index.
    return (height - 1 - y) * width + x;
}

void rst::rasterizer::set_pixel(const Vector2i& point, const Eigen::Vector3f& color)
{
    if (point.x() < 0 || point.x() >= width || point.y() < 0 || point.y() >= height)
    {
        return;
    }

    int ind = (height - 1 - point.y()) * width + point.x();
    frame_buf[ind] = color;
}

void rst::rasterizer::set_vertex_shader(std::function<Eigen::Vector3f(vertex_shader_payload)> vert_shader)
{
    vertex_shader = vert_shader;
}

void rst::rasterizer::set_fragment_shader(std::function<Eigen::Vector3f(fragment_shader_payload)> frag_shader)
{
    fragment_shader = frag_shader;
}
