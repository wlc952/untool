#include "llm/llmruntime.h"
using namespace llmrun;

int main() {
    const char* model_path = "/data/qwen2.5-3b_int4_seq4096_1dev.bmodel";
    std::vector<int> tokens = {1, 73441, 1836, 5, 23523, 73440, 5, 73441, 43686, 5}; // 你好
    // std::vector<int> tokens = {1, 73441, 1836, 5, 13600, 60306, 73440, 5, 73441, 43686, 5}; // 你是谁
    llmbase llm = llm_init(model_path, 0);


    int token = 0;
    token = llm_forward_first(llm, tokens.data(), tokens.size());
    logdebug<<token<<debugendl;

    for (int i = 0; i < 8; i++) {
        token = llm_forward_next(llm);
        logdebug<<token<<debugendl;
    }
    
    llm_free(llm);
    return 0;
}
// 73441 31382 29825