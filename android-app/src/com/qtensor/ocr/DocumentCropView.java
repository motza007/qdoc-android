package com.qtensor.ocr;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.view.MotionEvent;
import android.view.View;

import java.util.Arrays;

public final class DocumentCropView extends View {

    private Bitmap bitmap;
    private final float[] quad = new float[]{0.04f, 0.04f, 0.96f, 0.04f, 0.96f, 0.96f, 0.04f, 0.96f};
    private final RectF drawRect = new RectF();
    private final Paint bmpPaint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private final Paint shadePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint linePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint handleFillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint handleStrokePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path clipPath = new Path();
    private final Path borderPath = new Path();
    private final float density;

    private int activeCorner = -1;

    public DocumentCropView(Context ctx) {
        super(ctx);
        density = ctx.getResources().getDisplayMetrics().density;
        shadePaint.setColor(0x880F172A);
        shadePaint.setStyle(Paint.Style.FILL);

        linePaint.setColor(0xFF10B981);
        linePaint.setStyle(Paint.Style.STROKE);
        linePaint.setStrokeWidth(2.5f * density);

        handleFillPaint.setColor(0xFF10B981);
        handleFillPaint.setStyle(Paint.Style.FILL);

        handleStrokePaint.setColor(Color.WHITE);
        handleStrokePaint.setStyle(Paint.Style.STROKE);
        handleStrokePaint.setStrokeWidth(2.8f * density);
    }

    public void setImageBitmap(Bitmap bmp, float[] initialQuad) {
        this.bitmap = bmp;
        if (initialQuad != null && initialQuad.length == 8) {
            System.arraycopy(initialQuad, 0, this.quad, 0, 8);
        } else {
            resetFullQuad();
        }
        invalidate();
    }

    public void resetFullQuad() {
        quad[0] = 0.0f; quad[1] = 0.0f;
        quad[2] = 1.0f; quad[3] = 0.0f;
        quad[4] = 1.0f; quad[5] = 1.0f;
        quad[6] = 0.0f; quad[7] = 1.0f;
        invalidate();
    }

    public void setQuad(float[] q) {
        if (q != null && q.length == 8) {
            System.arraycopy(q, 0, this.quad, 0, 8);
            invalidate();
        }
    }

    public float[] getQuadCopy() {
        return Arrays.copyOf(quad, 8);
    }

    private void updateDrawRect() {
        if (bitmap == null || bitmap.getWidth() <= 0 || bitmap.getHeight() <= 0) {
            drawRect.set(0, 0, getWidth(), getHeight());
            return;
        }
        float pad = 16f * density;
        float vw = Math.max(1f, getWidth() - 2f * pad);
        float vh = Math.max(1f, getHeight() - 2f * pad);
        float bw = bitmap.getWidth();
        float bh = bitmap.getHeight();
        float scale = Math.min(vw / bw, vh / bh);
        float rw = bw * scale;
        float rh = bh * scale;
        float left = (getWidth() - rw) * 0.5f;
        float top = (getHeight() - rh) * 0.5f;
        drawRect.set(left, top, left + rw, top + rh);
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        canvas.drawColor(0xFF0F172A);
        if (bitmap == null || bitmap.isRecycled()) return;

        updateDrawRect();
        canvas.drawBitmap(bitmap, null, drawRect, bmpPaint);

        float x0 = drawRect.left + quad[0] * drawRect.width();
        float y0 = drawRect.top + quad[1] * drawRect.height();
        float x1 = drawRect.left + quad[2] * drawRect.width();
        float y1 = drawRect.top + quad[3] * drawRect.height();
        float x2 = drawRect.left + quad[4] * drawRect.width();
        float y2 = drawRect.top + quad[5] * drawRect.height();
        float x3 = drawRect.left + quad[6] * drawRect.width();
        float y3 = drawRect.top + quad[7] * drawRect.height();

        clipPath.reset();
        clipPath.setFillType(Path.FillType.EVEN_ODD);
        clipPath.addRect(drawRect, Path.Direction.CW);
        clipPath.moveTo(x0, y0);
        clipPath.lineTo(x1, y1);
        clipPath.lineTo(x2, y2);
        clipPath.lineTo(x3, y3);
        clipPath.close();
        canvas.drawPath(clipPath, shadePaint);

        borderPath.reset();
        borderPath.moveTo(x0, y0);
        borderPath.lineTo(x1, y1);
        borderPath.lineTo(x2, y2);
        borderPath.lineTo(x3, y3);
        borderPath.close();
        canvas.drawPath(borderPath, linePaint);

        float rNormal = 11f * density;
        float rActive = 15f * density;
        float[] px = new float[]{x0, x1, x2, x3};
        float[] py = new float[]{y0, y1, y2, y3};
        for (int i = 0; i < 4; i++) {
            float r = (i == activeCorner) ? rActive : rNormal;
            canvas.drawCircle(px[i], py[i], r, handleFillPaint);
            canvas.drawCircle(px[i], py[i], r, handleStrokePaint);
        }
    }

    @Override
    public boolean onTouchEvent(MotionEvent ev) {
        if (bitmap == null || drawRect.width() <= 1f || drawRect.height() <= 1f) return false;
        float tx = ev.getX();
        float ty = ev.getY();
        switch (ev.getActionMasked()) {
            case MotionEvent.ACTION_DOWN: {
                float hitR = 32f * density;
                float bestD = hitR * hitR;
                activeCorner = -1;
                for (int i = 0; i < 4; i++) {
                    float cx = drawRect.left + quad[i * 2] * drawRect.width();
                    float cy = drawRect.top + quad[i * 2 + 1] * drawRect.height();
                    float dx = tx - cx;
                    float dy = ty - cy;
                    float d2 = dx * dx + dy * dy;
                    if (d2 <= bestD) {
                        bestD = d2;
                        activeCorner = i;
                    }
                }
                invalidate();
                return activeCorner >= 0;
            }
            case MotionEvent.ACTION_MOVE: {
                if (activeCorner >= 0) {
                    float nx = (tx - drawRect.left) / drawRect.width();
                    float ny = (ty - drawRect.top) / drawRect.height();
                    quad[activeCorner * 2] = Math.max(0f, Math.min(1f, nx));
                    quad[activeCorner * 2 + 1] = Math.max(0f, Math.min(1f, ny));
                    invalidate();
                    return true;
                }
                break;
            }
            case MotionEvent.ACTION_UP:
            case MotionEvent.ACTION_CANCEL:
                if (activeCorner >= 0) {
                    activeCorner = -1;
                    invalidate();
                    return true;
                }
                break;
        }
        return super.onTouchEvent(ev);
    }

    public static float[] autoDetectDocumentQuad(Bitmap bmp) {
        float[] fallback = new float[]{0.03f, 0.03f, 0.97f, 0.03f, 0.97f, 0.97f, 0.03f, 0.97f};
        if (bmp == null || bmp.getWidth() < 32 || bmp.getHeight() < 32) return fallback;

        float scale = Math.min(1.0f, 280.0f / Math.max(bmp.getWidth(), bmp.getHeight()));
        int w = Math.max(24, Math.round(bmp.getWidth() * scale));
        int h = Math.max(24, Math.round(bmp.getHeight() * scale));
        Bitmap small = Bitmap.createScaledBitmap(bmp, w, h, true);
        int n = w * h;
        int[] px = new int[n];
        small.getPixels(px, 0, w, 0, 0, w, h);
        small.recycle();

        int[] luma = new int[n];
        int[] hist = new int[256];
        for (int i = 0; i < n; i++) {
            int c = px[i];
            int r = (c >> 16) & 0xFF;
            int g = (c >> 8) & 0xFF;
            int b = c & 0xFF;
            int y = (299 * r + 587 * g + 114 * b) / 1000;
            luma[i] = y;
            hist[y]++;
        }

        int p20 = 0, p90 = 255, acc = 0;
        int t20 = n / 5, t90 = (n * 9) / 10;
        for (int v = 0; v < 256; v++) {
            acc += hist[v];
            if (acc >= t20) { p20 = v; break; }
        }
        acc = 0;
        for (int v = 0; v < 256; v++) {
            acc += hist[v];
            if (acc >= t90) { p90 = v; break; }
        }
        if (p90 - p20 < 32) return fallback;

        int thresh = p20 + Math.round(0.48f * (p90 - p20));
        byte[] mask = new byte[n];
        for (int i = 0; i < n; i++) {
            mask[i] = (luma[i] >= thresh) ? (byte) 1 : (byte) 0;
        }

        // Keep largest 4-connected bright component
        int[] vis = new int[n];
        int[] q = new int[n];
        int bestCount = 0;
        int bestLabel = 0;
        int curLabel = 0;
        for (int i = 0; i < n; i++) {
            if (mask[i] == 0 || vis[i] != 0) continue;
            curLabel++;
            int head = 0, tail = 0;
            q[tail++] = i;
            vis[i] = curLabel;
            while (head < tail) {
                int p = q[head++];
                int x = p % w;
                int y = p / w;
                if (x > 0 && mask[p - 1] != 0 && vis[p - 1] == 0) { vis[p - 1] = curLabel; q[tail++] = p - 1; }
                if (x + 1 < w && mask[p + 1] != 0 && vis[p + 1] == 0) { vis[p + 1] = curLabel; q[tail++] = p + 1; }
                if (y > 0 && mask[p - w] != 0 && vis[p - w] == 0) { vis[p - w] = curLabel; q[tail++] = p - w; }
                if (y + 1 < h && mask[p + w] != 0 && vis[p + w] == 0) { vis[p + w] = curLabel; q[tail++] = p + w; }
            }
            if (tail > bestCount) {
                bestCount = tail;
                bestLabel = curLabel;
            }
        }
        if (bestCount < n / 6) return fallback;

        float minSum = 1e9f, maxSum = -1e9f, minDiff = 1e9f, maxDiff = -1e9f;
        float tlx = 0, tly = 0, trx = 1, tryy = 0, brx = 1, bry = 1, blx = 0, bly = 1;
        for (int y = 0; y < h; y++) {
            float fy = (y + 0.5f) / h;
            for (int x = 0; x < w; x++) {
                int idx = y * w + x;
                if (vis[idx] != bestLabel) continue;
                float fx = (x + 0.5f) / w;
                float s = fx + fy;
                float d = fx - fy;
                if (s < minSum) { minSum = s; tlx = fx; tly = fy; }
                if (s > maxSum) { maxSum = s; brx = fx; bry = fy; }
                if (d > maxDiff) { maxDiff = d; trx = fx; tryy = fy; }
                if (d < minDiff) { minDiff = d; blx = fx; bly = fy; }
            }
        }

        // Shoelace area check to reject degenerate quads
        float area = 0.5f * Math.abs(
                (tlx * tryy - trx * tly) +
                (trx * bry - brx * tryy) +
                (brx * bly - blx * bry) +
                (blx * tly - tlx * bly));
        if (area < 0.20f || (trx - tlx) < 0.30f || (brx - blx) < 0.30f || (bly - tly) < 0.30f || (bry - tryy) < 0.30f) {
            return fallback;
        }
        return new float[]{
                Math.max(0f, tlx - 0.01f), Math.max(0f, tly - 0.01f),
                Math.min(1f, trx + 0.01f), Math.max(0f, tryy - 0.01f),
                Math.min(1f, brx + 0.01f), Math.min(1f, bry + 0.01f),
                Math.max(0f, blx - 0.01f), Math.min(1f, bly + 0.01f)
        };
    }

    public static Bitmap warpPerspective(Bitmap src, float[] normQuad8, int maxOutSide) {
        if (src == null || normQuad8 == null || normQuad8.length != 8) return src;
        float sw = src.getWidth();
        float sh = src.getHeight();
        float[] srcPts = new float[]{
                normQuad8[0] * sw, normQuad8[1] * sh,
                normQuad8[2] * sw, normQuad8[3] * sh,
                normQuad8[4] * sw, normQuad8[5] * sh,
                normQuad8[6] * sw, normQuad8[7] * sh
        };

        float wTop = (float) Math.hypot(srcPts[2] - srcPts[0], srcPts[3] - srcPts[1]);
        float wBot = (float) Math.hypot(srcPts[4] - srcPts[6], srcPts[5] - srcPts[7]);
        float hLeft = (float) Math.hypot(srcPts[6] - srcPts[0], srcPts[7] - srcPts[1]);
        float hRight = (float) Math.hypot(srcPts[4] - srcPts[2], srcPts[5] - srcPts[3]);

        float rawW = Math.max(64f, Math.max(wTop, wBot));
        float rawH = Math.max(64f, Math.max(hLeft, hRight));
        float scale = Math.min(1.0f, (float) maxOutSide / Math.max(rawW, rawH));
        int outW = Math.max(64, Math.round(rawW * scale));
        int outH = Math.max(64, Math.round(rawH * scale));

        float[] dstPts = new float[]{
                0f, 0f,
                outW, 0f,
                outW, outH,
                0f, outH
        };
        Matrix m = new Matrix();
        if (!m.setPolyToPoly(srcPts, 0, dstPts, 0, 4)) {
            return src;
        }
        Bitmap out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888);
        Canvas c = new Canvas(out);
        c.drawColor(Color.WHITE);
        Paint p = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
        c.drawBitmap(src, m, p);
        return out;
    }
}
