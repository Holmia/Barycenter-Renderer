cmake_minimum_required(VERSION 3.15)

# vcpkg toolchain must be set before project().
# Priority:
# 1. -DCMAKE_TOOLCHAIN_FILE=... from the command line
# 2. VCPKG_ROOT environment variable
# 3. Local fallback path for this machine
if(NOT DEFINED CMAKE_TOOLCHAIN_FILE)
    if(DEFINED ENV{VCPKG_ROOT} AND EXISTS "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake")
        set(CMAKE_TOOLCHAIN_FILE "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake"
            CACHE STRING "Vcpkg toolchain file")
    elseif(EXISTS "D:/Config/vcpkg/scripts/buildsystems/vcpkg.cmake")
        set(CMAKE_TOOLCHAIN_FILE "D:/Config/vcpkg/scripts/buildsystems/vcpkg.cmake"
            CACHE STRING "Vcpkg toolchain file")
    endif()
endif()

project(SmallRenderer VERSION 0.1.0 LANGUAGES CXX)

# C++ language level for the whole project.
# Change 17 -> 20, etc. if later homework or libraries require a newer standard.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Required third-party libraries.
# If you add/remove external dependencies, this is one of the main places to edit.
find_package(Eigen3 CONFIG REQUIRED)
find_package(OpenCV REQUIRED)
find_package(glfw3 REQUIRED)
find_package(glad REQUIRED)

# Source files compiled into the executable.
# When you create a new .cpp file, add it here so CMake will build it.
# Header files are listed mainly to make IDE project views cleaner.
add_executable(renderer
    main.cpp
    rasterizer.hpp
    rasterizer.cpp
    Texture.cpp
    Triangle.hpp
    Triangle.cpp
)

# Libraries linked to the executable.
# If CMake ever complains about missing symbols, this block is the first place to inspect.
target_link_libraries(renderer PRIVATE
    Eigen3::Eigen
    ${OpenCV_LIBS}
    glfw
    glad::glad
)

# Extra include directories exposed to this target.
# OpenCV usually needs this explicitly; Eigen is already covered by Eigen3::Eigen.
target_include_directories(renderer PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)
