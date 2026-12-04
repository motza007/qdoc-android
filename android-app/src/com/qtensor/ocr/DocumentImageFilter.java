package com.qtensor.ocr;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.ColorMatrix;
import android.graphics.ColorMatrixColorFilter;
import android.graphics.Paint;

/**
 * Pure Android ColorMatrix document scan enhancer (zero external dependencies):
 * - MODE_ORIGINAL: untouched photo
 * - MODE_CRISP: bright white-point lift & contrast boost to remove yellow/shadow casts
 * - MODE_BW: crisp high-contrast photocopy grayscale
 */
public final class DocumentImageFilter {

    public static final int MODE_ORIGINAL = 0;
    public static final int MODE_CRISP = 1;
    public static final int MODE_BW = 2;

    private DocumentImageFilter() {}

    public static ColorMatrixColorFilter createColorFilter(int mode) {
        if (mode == MODE_CRISP) {
            float c = 1.26f;
            float t = (-0.5f * c + 0.5f) * 255f + 18f;
            ColorMatrix cm = new ColorMatrix(new float[]{
                    c, 0, 0, 0, t,
                    0, c, 0, 0, t,
                    0, 0, c, 0, t,
                    0, 0, 0, 1, 0
            });
            return new ColorMatrixColorFilter(cm);
        }
        if (mode == MODE_BW) {
            ColorMatrix sat = new ColorMatrix();
            sat.setSaturation(0f);
            float c = 1.65f;
            float t = (-0.5f * c + 0.5f) * 255f + 26f;
            ColorMatrix con = new ColorMatrix(new float[]{
                    c, 0, 0, 0, t,
                    0, c, 0, 0, t,
                    0, 0, c, 0, t,
                    0, 0, 0, 1, 0
            });
            sat.postConcat(con);
            return new ColorMatrixColorFilter(sat);
        }
        return null;
    }

    public static Bitmap applyToBitmap(Bitmap src, int mode) {
        if (src == null || src.isRecycled() || mode == MODE_ORIGINAL) return src;
        ColorMatrixColorFilter cf = createColorFilter(mode);
        if (cf == null) return src;
        Bitmap out = Bitmap.createBitmap(src.getWidth(), src.getHeight(), Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(out);
        Paint p = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
        p.setColorFilter(cf);
        canvas.drawBitmap(src, 0f, 0f, p);
        return out;
    }
}
