add_executable(detect main.cc utils/dct.cc utils/image.cc)

target_include_directories(detect PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(detect
    PNG::PNG
    JPEG::JPEG
    OpenMP::OpenMP_CXX
)
