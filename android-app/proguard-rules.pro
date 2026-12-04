-keepattributes SourceFile,LineNumberTable
-keep class com.qtensor.ocr.QTensorOcrNative { *; }
-keep class com.qtensor.ocr.QTensorOcrNative$* { *; }
-keepclassmembers class * {
    @android.webkit.JavascriptInterface <methods>;
}
-dontwarn com.google.android.gms.**
