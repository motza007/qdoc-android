package com.qtensor.ocr;

public final class QTensorOcrNative {
    static {
        System.loadLibrary("qtensor_ocr_jni");
    }

    public interface StreamCallback {
        void onProgress(int pct, String phase);
        void onPartialMarkdown(int tokens, String markdown);
    }

    private QTensorOcrNative() {}

    public static native long nativeCreate(int threads);
    public static native int nativeLoadText(long handle, String qocrPath);
    public static native int nativeLoadMarkdown(long handle, String qocrmdPath, String qtokPath);
    public static native int nativeLoadNlp(long handle, String qnlpPath);
    public static native int nativeLoadLayout(long handle, String qlayoutPath);
    public static native void nativeUnloadLayout(long handle);
    public static native int nativeLoadTable(long handle, String qtablePath);
    public static native void nativeUnloadTable(long handle);
    public static native String nativeAnalyzeNlpJson(long handle, String rawMarkdown);
    public static native String nativeDetectTextBoxesJson(long handle, String imagePath);
    public static native String nativeRunTextFile(long handle, String imagePath);
    public static native String nativeRunMarkdownFile(long handle, String imagePath, int maxSide, int maxTokens);
    public static native String nativeRunMarkdownStream(
            long handle, String imagePath, int maxSide, int maxTokens, StreamCallback callback);
    public static native String nativeRunHybridStream(
            long handle, String imagePath, int layoutMaxSide, int maxTokens, StreamCallback callback);
    public static native void nativeCancel(long handle);
    public static native void nativeSetQualityMode(long handle, boolean detailed);
    public static native void nativeDestroy(long handle);
}
