#include "sherpa-onnx/c-api/c-api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <memory>
#include <vector>
#include <iostream>
#include <string>
#include <io.h>  // Windows _access_s 函数头文件

// 必须在包含 windows.h 前定义系统版本宏（确保 API 兼容性）
#define _WIN32_WINNT 0x0501
#include <windows.h>
#include <mmsystem.h>
#pragma comment(lib, "winmm.lib")

// 库依赖配置（根据实际编译目录调整）
#pragma comment(lib, "libs/Debug/sherpa-onnx-c-api.lib")
#pragma comment(lib, "libs/Debug/sherpa-onnx-core.lib")
#pragma comment(lib, "libs/Debug/onnxruntime.lib")
#pragma comment(lib, "libs/Debug/sherpa-onnx-kaldifst-core.lib")
#pragma comment(lib, "libs/Debug/sherpa-onnx-fst.lib")
#pragma comment(lib, "libs/Debug/ssentencepiece_core.lib")
#pragma comment(lib, "libs/Debug/kaldi-decoder-core.lib")
#pragma comment(lib, "libs/Debug/kaldi-native-fbank-core.lib")
#pragma comment(lib, "libs/Debug/cppinyin_core.lib")
#pragma comment(lib, "libs/Debug/piper_phonemize.lib")
#pragma comment(lib, "libs/Debug/add-punctuation-c-api.lib")
#pragma comment(lib, "libs/Debug/kissfft-float.lib")
#pragma comment(lib, "libs/Debug/sherpa-onnx-fstfar.lib")

// 全局配置常量（可根据模型调整）
const int SAMPLE_RATE = 16000;       // 模型采样率（必须与训练一致）
const int FEATURE_DIM = 80;          // 特征维度（必须与模型一致）
const int NUM_THREADS = 4;           // 推理线程数
const int MAX_ACTIVE_PATHS = 4;      // beam search 最大活跃路径数
const int BUFFER_DURATION_MS = 200;  // 音频缓冲区时长（200ms）
const int SAMPLES_PER_BUFFER = SAMPLE_RATE * BUFFER_DURATION_MS / 1000;  // 每个缓冲区的采样点数
const int BUFFER_COUNT = 2;          // 音频缓冲区数量（循环使用）

// 上下文结构体：用于在回调函数中传递识别器和流
struct StreamContext {
    const SherpaOnnxOnlineRecognizer* recognizer;
    const SherpaOnnxOnlineStream* stream;
};

// 音频设备输入回调函数（Windows MM 音频 API）
static void CALLBACK WaveInCallback(HWAVEIN hWaveIn, UINT uMsg, DWORD_PTR dwInstance, DWORD_PTR dwParam1, DWORD_PTR dwParam2) {
    if (uMsg != WIM_DATA) return;  // 只处理数据到达消息

    // 从 dwInstance 获取上下文（直接传递的 StreamContext 指针）
    StreamContext* pCtx = reinterpret_cast<StreamContext*>(dwInstance);
    if (!pCtx || !pCtx->recognizer || !pCtx->stream) return;

    // 获取音频缓冲区数据
    WAVEHDR* pHdr = reinterpret_cast<WAVEHDR*>(dwParam1);
    if (!(pHdr->dwFlags & WHDR_DONE)) return;  // 缓冲区未就绪则返回

    // 计算实际采样数（16bit 音频：字节数 / 2）
    int sampleCount = pHdr->dwBytesRecorded / sizeof(short);
    if (sampleCount <= 0) {
        waveInAddBuffer(hWaveIn, pHdr, sizeof(WAVEHDR));  // 重新提交空缓冲区
        return;
    }

    // 将 16bit 整数音频转换为 float（Sherpa-ONNX 要求输入为 [-1, 1] 范围的 float）
    short* p16BitData = reinterpret_cast<short*>(pHdr->lpData);
    std::vector<float> floatData(sampleCount);  // 用 vector 自动管理内存，避免泄漏
    for (int i = 0; i < sampleCount; ++i) {
        floatData[i] = p16BitData[i] / 32768.0f;  // 16bit -> float 归一化
    }

    // 推送音频数据到 Sherpa-ONNX 识别流
    SherpaOnnxOnlineStreamAcceptWaveform(
        pCtx->stream,
        SAMPLE_RATE,
        floatData.data(),
        sampleCount
    );

    // 当流准备好时执行解码
    while (SherpaOnnxIsOnlineStreamReady(pCtx->recognizer, pCtx->stream)) {
        SherpaOnnxDecodeOnlineStream(pCtx->recognizer, pCtx->stream);
    }

    // 获取并打印实时识别结果（非最终结果）
    const SherpaOnnxOnlineRecognizerResult* pResult = SherpaOnnxGetOnlineStreamResult(pCtx->recognizer, pCtx->stream);
    if (pResult && strlen(pResult->text) > 0) {
        printf("\r实时识别: %s", pResult->text);
        fflush(stdout);  // 强制刷新输出缓冲区，确保实时显示
    }
    SherpaOnnxDestroyOnlineRecognizerResult(pResult);  // 释放结果资源

    // 重新提交缓冲区，继续采集音频
    waveInAddBuffer(hWaveIn, pHdr, sizeof(WAVEHDR));
}

// 初始化 Sherpa-ONNX 识别器
const SherpaOnnxOnlineRecognizer* InitSherpaRecognizer(const std::string& modelDir) {
    SherpaOnnxOnlineRecognizerConfig config;
    memset(&config, 0, sizeof(config));  // 初始化配置结构体为 0

    // 1. 模型路径配置（拼接绝对路径，避免相对路径问题）
    std::string tokensPath = modelDir + "\\tokens.txt";
    std::string encoderPath = modelDir + "\\encoder.onnx";
    std::string decoderPath = modelDir + "\\decoder.onnx";
    std::string joinerPath = modelDir + "\\joiner.onnx";

    // 检查模型文件是否存在（Windows 用 _access_s 函数）
    if (_access_s(tokensPath.c_str(), 0) != 0) {
        fprintf(stderr, "错误：找不到 tokens.txt！路径：%s\n", tokensPath.c_str());
        return nullptr;
    }
    if (_access_s(encoderPath.c_str(), 0) != 0) {
        fprintf(stderr, "错误：找不到 encoder.onnx！路径：%s\n", encoderPath.c_str());
        return nullptr;
    }
    if (_access_s(decoderPath.c_str(), 0) != 0) {
        fprintf(stderr, "错误：找不到 decoder.onnx！路径：%s\n", decoderPath.c_str());
        return nullptr;
    }
    if (_access_s(joinerPath.c_str(), 0) != 0) {
        fprintf(stderr, "错误：找不到 joiner.onnx！路径：%s\n", joinerPath.c_str());
        return nullptr;
    }

    // 设置模型路径
    config.model_config.tokens = tokensPath.c_str();
    config.model_config.transducer.encoder = encoderPath.c_str();
    config.model_config.transducer.decoder = decoderPath.c_str();
    config.model_config.transducer.joiner = joinerPath.c_str();

    // 2. 推理配置（Windows 平台优化）
    config.model_config.num_threads = NUM_THREADS;
    config.model_config.provider = "cpu";  // 若编译了 CUDA 版本，可改为 "cuda"
    config.decoding_method = "modified_beam_search";
    config.max_active_paths = MAX_ACTIVE_PATHS;

    // 3. 音频特征配置（必须与模型训练参数完全一致！）
    config.feat_config.sample_rate = SAMPLE_RATE;
    config.feat_config.feature_dim = FEATURE_DIM;

    // 4. 创建识别器并检查
    const SherpaOnnxOnlineRecognizer* recognizer = SherpaOnnxCreateOnlineRecognizer(&config);
    if (!recognizer) {
        fprintf(stderr, "错误：创建 Sherpa-ONNX 识别器失败！\n");
        fprintf(stderr, "可能原因：1. 模型文件损坏 2. ONNX Runtime 版本不兼容 3. 依赖库缺失\n");
    }

    return recognizer;
}

// 初始化 Windows 麦克风音频输入（直接传递上下文指针）
HWAVEIN InitMicrophoneInput(StreamContext* pCtx) {
    HWAVEIN hWaveIn = nullptr;
    WAVEFORMATEX waveFormat;

    // 配置音频格式：16kHz、16bit、单声道 PCM（模型要求）
    memset(&waveFormat, 0, sizeof(waveFormat));
    waveFormat.wFormatTag = WAVE_FORMAT_PCM;
    waveFormat.nChannels = 1;                // 单声道
    waveFormat.nSamplesPerSec = SAMPLE_RATE; // 采样率
    waveFormat.wBitsPerSample = 16;          // 16bit 精度
    waveFormat.nBlockAlign = waveFormat.nChannels * waveFormat.wBitsPerSample / 8;  // 2 字节/块
    waveFormat.nAvgBytesPerSec = waveFormat.nSamplesPerSec * waveFormat.nBlockAlign; // 32000 字节/秒
    waveFormat.cbSize = 0;                   // PCM 格式无额外信息

    // 打开音频输入设备：直接将上下文指针传入 dwInstance 参数
    MMRESULT result = waveInOpen(
        &hWaveIn,
        WAVE_MAPPER,                          // 自动选择默认麦克风
        &waveFormat,
        reinterpret_cast<DWORD_PTR>(WaveInCallback),  // 回调函数
        reinterpret_cast<DWORD_PTR>(pCtx),    // 传递上下文（无需 waveInSetWindowLongPtr）
        CALLBACK_FUNCTION                     // 回调函数模式
    );

    if (result != MMSYSERR_NOERROR) {
        fprintf(stderr, "错误：打开麦克风失败！错误码：%d\n", result);
        switch (result) {
        case MMSYSERR_NODRIVER: fprintf(stderr, "原因：无可用音频驱动\n"); break;
        //case MMSYSERR_DEVICEINUSE: fprintf(stderr, "原因：麦克风已被其他程序占用\n"); break;
        //case MMSYSERR_BADFORMAT: fprintf(stderr, "原因：音频格式不支持\n"); break;
        default: fprintf(stderr, "原因：未知错误\n"); break;
        }
        return nullptr;
    }

    // 分配并准备音频缓冲区（循环使用 2 个缓冲区）
    for (int i = 0; i < BUFFER_COUNT; ++i) {
        WAVEHDR* pHdr = new WAVEHDR();
        memset(pHdr, 0, sizeof(WAVEHDR));

        // 计算缓冲区大小：200ms 音频的字节数
        int bufferSize = SAMPLES_PER_BUFFER * waveFormat.wBitsPerSample / 8;
        pHdr->lpData = new char[bufferSize];
        pHdr->dwBufferLength = bufferSize;

        // 准备缓冲区并添加到输入队列
        result = waveInPrepareHeader(hWaveIn, pHdr, sizeof(WAVEHDR));
        if (result != MMSYSERR_NOERROR) {
            fprintf(stderr, "错误：准备音频缓冲区失败！错误码：%d\n", result);
            delete[] pHdr->lpData;
            delete pHdr;
            // 释放已创建的缓冲区
            for (int j = 0; j < i; ++j) {
                WAVEHDR* pPrevHdr = reinterpret_cast<WAVEHDR*>(waveInUnprepareHeader(hWaveIn, nullptr, sizeof(WAVEHDR)));
                if (pPrevHdr) {
                    delete[] pPrevHdr->lpData;
                    delete pPrevHdr;
                }
            }
            waveInClose(hWaveIn);
            return nullptr;
        }

        // 添加缓冲区到采集队列
        result = waveInAddBuffer(hWaveIn, pHdr, sizeof(WAVEHDR));
        if (result != MMSYSERR_NOERROR) {
            fprintf(stderr, "错误：添加音频缓冲区失败！错误码：%d\n", result);
            waveInUnprepareHeader(hWaveIn, pHdr, sizeof(WAVEHDR));
            delete[] pHdr->lpData;
            delete pHdr;
            // 释放已创建的缓冲区
            for (int j = 0; j < i; ++j) {
                WAVEHDR* pPrevHdr = reinterpret_cast<WAVEHDR*>(waveInUnprepareHeader(hWaveIn, nullptr, sizeof(WAVEHDR)));
                if (pPrevHdr) {
                    delete[] pPrevHdr->lpData;
                    delete pPrevHdr;
                }
            }
            waveInClose(hWaveIn);
            return nullptr;
        }
    }

    return hWaveIn;
}

// 释放音频输入资源（正确释放缓冲区和设备）
void ReleaseMicrophoneInput(HWAVEIN hWaveIn) {
    if (!hWaveIn) return;

    // 停止采集并重置设备
    waveInStop(hWaveIn);
    waveInReset(hWaveIn);

    // 释放所有音频缓冲区
    for (int i = 0; i < BUFFER_COUNT; ++i) {
        WAVEHDR hdr;
        memset(&hdr, 0, sizeof(hdr));
        // 从设备中取出缓冲区并释放
        MMRESULT result = waveInUnprepareHeader(hWaveIn, &hdr, sizeof(hdr));
        if (result == MMSYSERR_NOERROR && hdr.lpData) {
            delete[] hdr.lpData;
        }
    }

    // 关闭音频设备
    waveInClose(hWaveIn);
}

int main(int argc, char* argv[]) {
#if 0
    // 检查命令行参数（传入模型目录路径）
    if (argc != 2) {
        fprintf(stderr, "用法：%s <模型目录路径>\n", argv[0]);
        fprintf(stderr, "示例：%s D:\\models\\sherpa-onnx-zh-en\n", argv[0]);
        return -1;
    }
    std::string modelDir = argv[1];
#else
    std::string modelDir = "./";
#endif

    // 1. 初始化 Sherpa-ONNX 识别器
    printf("正在初始化识别器...\n");
    const SherpaOnnxOnlineRecognizer* recognizer = InitSherpaRecognizer(modelDir);
    if (!recognizer) return -1;

    // 2. 创建识别流
    const SherpaOnnxOnlineStream* stream = SherpaOnnxCreateOnlineStream(recognizer);
    if (!stream) {
        fprintf(stderr, "错误：创建识别流失败！\n");
        SherpaOnnxDestroyOnlineRecognizer(recognizer);
        return -1;
    }

    // 3. 初始化上下文（传递识别器和流到回调函数）
    StreamContext ctx = { recognizer, stream };

    // 4. 初始化麦克风输入（直接传递上下文）
    printf("正在初始化麦克风...\n");
    HWAVEIN hWaveIn = InitMicrophoneInput(&ctx);
    if (!hWaveIn) {
        SherpaOnnxDestroyOnlineStream(stream);
        SherpaOnnxDestroyOnlineRecognizer(recognizer);
        return -1;
    }

    // 5. 开始音频采集和实时识别
    printf("开始实时语音识别（按 Ctrl+C 退出）...\n");
    waveInStart(hWaveIn);

    // 阻塞主线程（等待用户中断）
    while (true) {
        Sleep(1000);  // 避免 CPU 空转
    }

    // 6. 资源释放（实际运行时通过 Ctrl+C 中断，此处为完整释放流程）
    ReleaseMicrophoneInput(hWaveIn);
    SherpaOnnxDestroyOnlineStream(stream);
    SherpaOnnxDestroyOnlineRecognizer(recognizer);

    return 0;
}