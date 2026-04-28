# Small Renderer

一个用 C++ 写的小型 CPU 软光栅化渲染器。项目会加载 OBJ 模型，执行 model/view/projection 变换、三角形光栅化、透视正确插值、z-buffer 深度测试，并通过 fragment shader 输出不同渲染效果。

## Features

- OBJ model loading
- CPU triangle rasterization
- Perspective projection and viewport transform
- Depth buffering
- Blinn-Phong shading
- Texture, normal, bump, and displacement shader modes
- OpenCV preview and PNG output

## Requirements

- CMake 3.15+
- C++17 compiler
- vcpkg
- Eigen3, OpenCV, GLFW, glad

The included `vcpkg.json` records the third-party dependencies for reproducible setup.

## Build

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

If CMake cannot find vcpkg automatically, pass the toolchain file explicitly:

```powershell
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
cmake --build build --config Release
```

## Run

Interactive preview:

```powershell
.\build\Release\renderer.exe
```

Render one PNG from the command line:

```powershell
.\build\Release\renderer.exe output.png phong
```

Available shader modes:

- `phong`
- `texture`
- `normal`
- `bump`
- `displacement`

Use `a` and `d` in interactive mode to rotate the model. Press `Esc` to quit.

## Project Layout

- `main.cpp`: application entry, camera/projection setup, shader selection, model loading
- `rasterizer.*`: CPU rasterization pipeline and framebuffer/depth-buffer logic
- `Triangle.*`: triangle data container
- `Shader.hpp`: shader payload definitions
- `Texture.*`: image loading and UV sampling
- `models/`: sample OBJ models and textures
