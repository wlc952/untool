#include "runtime/miniruntime.h"
#include "runtime/minitensor.h"
#include "runtime/minibmrt.h"
#include <iostream>
#include <vector>
#include <algorithm>

using namespace minirun;
using namespace minitensor;

int test_minibmrt(const char *filename) {
    auto model_info = read_bmodel(filename, 0);
    move_to_device(&model_info);
    compile_io_addr(&model_info);
    fill_api_info(&model_info);
    run_model(&model_info, 0, 0);
    free_model(&model_info);
    return 0;
}

int main() {
    test_minibmrt("/data2/models/mineru/Layout/doclayout_yolo_docstructbench_imgsz1280_2501_f32.bmodel");
    return 0;
}