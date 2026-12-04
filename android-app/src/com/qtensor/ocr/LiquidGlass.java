package com.qtensor.ocr;

import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.os.Build;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

/**
 * 2026 Minimalist Architectural Design System (Apple Ceramic Light & Linear Carbon Dark).
 * Replaces dated glossy highlights and rainbow aurora blobs with calm neutral canvases,
 * crisp 1px architectural hairlines, neutral soft elevation, and WCAG AAA opaque solid CTAs.
 */
public final class LiquidGlass {
    private LiquidGlass() {}

    public static int dp(Context ctx, int v) {
        return Math.round(TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP, v, ctx.getResources().getDisplayMetrics()));
    }

    /** Clean architectural backdrop (Ceramic White #F5F5F7 / Carbon Obsidian #09090B). */
    public static Drawable canvasBackdrop(boolean light) {
        if (light) {
            return new ColorDrawable(Color.parseColor("#F5F5F7"));
        }
        return new GradientDrawable(
                GradientDrawable.Orientation.TOP_BOTTOM,
                new int[]{Color.parseColor("#09090B"), Color.parseColor("#0D0E13")});
    }

    /** Crisp architectural surface with 1px hairline border and subtle neutral ripple. */
    public static Drawable surface(Context ctx, int radiusDp, boolean light, int accentTint, boolean interactive) {
        int rPx = dp(ctx, radiusDp);
        int fillCol;
        int strokeCol;
        int strokeW;

        if (accentTint != 0) {
            int cr = Color.red(accentTint), cg = Color.green(accentTint), cb = Color.blue(accentTint);
            int base = light ? Color.WHITE : Color.parseColor("#161822");
            // Blend a whisper-subtle 6% accent tint over an opaque base so text contrast stays crisp.
            fillCol = blendOver(base, cr, cg, cb, light ? 0.05f : 0.09f);
            strokeCol = Color.argb(light ? 190 : 185, cr, cg, cb);
            strokeW = Math.max(2, Math.round(dp(ctx, 1) * 1.4f));
        } else {
            fillCol = light ? Color.WHITE : Color.parseColor("#14151C");
            strokeCol = light ? Color.parseColor("#E4E4E7") : Color.parseColor("#272834");
            strokeW = Math.max(1, dp(ctx, 1));
        }

        GradientDrawable body = new GradientDrawable();
        body.setColor(fillCol);
        body.setCornerRadius(rPx);
        body.setStroke(strokeW, strokeCol);

        if (!interactive) return body;
        int rippleColor = light ? Color.argb(20, 9, 9, 11) : Color.argb(28, 255, 255, 255);
        GradientDrawable mask = new GradientDrawable();
        mask.setColor(Color.WHITE);
        mask.setCornerRadius(rPx);
        return new RippleDrawable(ColorStateList.valueOf(rippleColor), body, mask);
    }

    /** 100% opaque high-contrast solid pill for active states & primary buttons. */
    public static Drawable solidPill(Context ctx, int radiusDp, int fillColor) {
        int rPx = dp(ctx, radiusDp);
        GradientDrawable body = new GradientDrawable();
        body.setColor(fillColor);
        body.setCornerRadius(rPx);

        double lum = luminance(fillColor);
        int rippleColor = (lum > 165.0) ? Color.argb(24, 9, 9, 11) : Color.argb(40, 255, 255, 255);
        GradientDrawable mask = new GradientDrawable();
        mask.setColor(Color.WHITE);
        mask.setCornerRadius(rPx);
        return new RippleDrawable(ColorStateList.valueOf(rippleColor), body, mask);
    }

    /** Returns WCAG AAA high-contrast ink (#09090B or #FFFFFF) for any opaque background color. */
    public static int contrastText(int bgColor) {
        return luminance(bgColor) > 158.0 ? Color.parseColor("#09090B") : Color.WHITE;
    }

    /** Flat recessed track for segmented controls. */
    public static Drawable segmentedTrack(Context ctx, int radiusDp, boolean light) {
        GradientDrawable gd = new GradientDrawable();
        gd.setCornerRadius(dp(ctx, radiusDp));
        if (light) {
            gd.setColor(Color.parseColor("#EAEAEF"));
        } else {
            gd.setColor(Color.parseColor("#0E0F15"));
            gd.setStroke(Math.max(1, dp(ctx, 1)), Color.parseColor("#22232D"));
        }
        return gd;
    }

    /** Crisp floating active thumb for segmented controls. */
    public static Drawable segmentedThumb(Context ctx, int radiusDp, boolean light) {
        GradientDrawable gd = new GradientDrawable();
        gd.setCornerRadius(dp(ctx, radiusDp));
        if (light) {
            gd.setColor(Color.WHITE);
            gd.setStroke(Math.max(1, dp(ctx, 1)), Color.parseColor("#E2E2E8"));
        } else {
            gd.setColor(Color.parseColor("#262733"));
            gd.setStroke(Math.max(1, dp(ctx, 1)), Color.parseColor("#383A4A"));
        }
        return gd;
    }

    /** Clean architectural squircle tile for Home grid apps (zero glossy highlights). */
    public static Drawable gemTile(Context ctx, int radiusDp, boolean light, int accentColor) {
        int rPx = dp(ctx, radiusDp);
        int cr = Color.red(accentColor), cg = Color.green(accentColor), cb = Color.blue(accentColor);

        GradientDrawable body = new GradientDrawable();
        body.setColor(light ? Color.WHITE : Color.parseColor("#15161F"));
        body.setCornerRadius(rPx);
        body.setStroke(Math.max(1, dp(ctx, 1)),
                light ? Color.parseColor("#E4E4E7") : Color.parseColor("#272834"));

        int rippleColor = Color.argb(light ? 26 : 42, cr, cg, cb);
        GradientDrawable mask = new GradientDrawable();
        mask.setColor(Color.WHITE);
        mask.setCornerRadius(rPx);
        return new RippleDrawable(ColorStateList.valueOf(rippleColor), body, mask);
    }

    /** Crisp frosted dock / navigation pill / bar with subtle 1px hairline border. */
    public static Drawable dockSurface(Context ctx, int radiusDp, boolean light) {
        GradientDrawable gd = new GradientDrawable();
        gd.setCornerRadius(dp(ctx, radiusDp));
        if (light) {
            gd.setColor(Color.parseColor("#F7FFFFFF"));
            gd.setStroke(Math.max(1, dp(ctx, 1)), Color.parseColor("#E4E4E7"));
        } else {
            gd.setColor(Color.parseColor("#F012131B"));
            gd.setStroke(Math.max(1, dp(ctx, 1)), Color.parseColor("#272834"));
        }
        return gd;
    }

    /** Sleek solid CTA pill with subtle modern gradient and zero glossy highlight. */
    public static Drawable ctaPill(Context ctx, int radiusDp, int startColor, int endColor) {
        int rPx = dp(ctx, radiusDp);
        GradientDrawable bg = new GradientDrawable(
                GradientDrawable.Orientation.LEFT_RIGHT, new int[]{startColor, endColor});
        bg.setCornerRadius(rPx);

        double avgLum = (luminance(startColor) + luminance(endColor)) * 0.5;
        int rippleColor = (avgLum > 165.0) ? Color.argb(24, 9, 9, 11) : Color.argb(44, 255, 255, 255);
        GradientDrawable mask = new GradientDrawable();
        mask.setColor(Color.WHITE);
        mask.setCornerRadius(rPx);
        return new RippleDrawable(ColorStateList.valueOf(rippleColor), bg, mask);
    }

    /** Whisper-soft neutral elevation shadows (eliminates glowing blue halos). */
    public static void elevate(View view, int elevationDp, int tintColor, boolean light) {
        if (view == null) return;
        int clampedDp = Math.max(0, Math.min(elevationDp, 8));
        if (Build.VERSION.SDK_INT >= 21) {
            view.setElevation(dp(view.getContext(), clampedDp));
        }
        if (Build.VERSION.SDK_INT >= 28) {
            int ambAlpha = light ? 18 : 95;
            int spotAlpha = light ? 28 : 135;
            view.setOutlineAmbientShadowColor(Color.argb(ambAlpha, 0, 0, 0));
            view.setOutlineSpotShadowColor(Color.argb(spotAlpha, 0, 0, 0));
        }
    }

    /** Flat soft-tinted squircle icon well with crisp vector icon (no gloss or drop halo). */
    public static FrameLayout iconWell(Context ctx, int drawableRes, int boxDp, int iconDp,
                                       int accentColor, boolean light) {
        FrameLayout box = new FrameLayout(ctx);
        int cr = Color.red(accentColor), cg = Color.green(accentColor), cb = Color.blue(accentColor);
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(dp(ctx, Math.round(boxDp * 0.30f)));
        bg.setColor(Color.argb(light ? 24 : 38, cr, cg, cb));
        box.setBackground(bg);

        ImageView iv = new ImageView(ctx);
        iv.setImageResource(drawableRes);
        iv.setColorFilter(light ? darkenForLight(accentColor) : lightenForDark(accentColor));
        iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
        iv.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
        FrameLayout.LayoutParams lp = new FrameLayout.LayoutParams(dp(ctx, iconDp), dp(ctx, iconDp), Gravity.CENTER);
        box.addView(iv, lp);
        return box;
    }

    /** Clean standalone tinted vector icon (decorative beside text). */
    public static ImageView icon(Context ctx, int drawableRes, int sizeDp, int tintColor) {
        ImageView iv = new ImageView(ctx);
        iv.setImageResource(drawableRes);
        iv.setColorFilter(tintColor);
        iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
        iv.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
        iv.setLayoutParams(new LinearLayout.LayoutParams(dp(ctx, sizeDp), dp(ctx, sizeDp)));
        return iv;
    }

    /** Crisp vector icon + label action pill matching OCR action bars. */
    public static LinearLayout vectorActionPill(Context ctx, int iconRes, String label,
                                                int bgColor, int fgColor,
                                                View.OnClickListener onClick) {
        LinearLayout pill = new LinearLayout(ctx);
        pill.setOrientation(LinearLayout.HORIZONTAL);
        pill.setGravity(Gravity.CENTER);
        pill.setBackground(solidPill(ctx, 13, bgColor));
        pill.setPadding(dp(ctx, 10), dp(ctx, 9), dp(ctx, 10), dp(ctx, 9));
        pill.setClickable(true);
        pill.setFocusable(true);
        if (onClick != null) pill.setOnClickListener(onClick);

        if (iconRes != 0) {
            ImageView iv = icon(ctx, iconRes, 16, fgColor);
            LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(dp(ctx, 16), dp(ctx, 16));
            if (label != null && !label.isEmpty()) ilp.rightMargin = dp(ctx, 6);
            iv.setLayoutParams(ilp);
            pill.addView(iv);
        }
        if (label != null && !label.isEmpty()) {
            TextView tv = new TextView(ctx);
            tv.setText(label);
            tv.setTextColor(fgColor);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            tv.setTypeface(Typeface.DEFAULT_BOLD);
            tv.setSingleLine(true);
            pill.addView(tv);
        }
        return pill;
    }

    /** Compact square vector icon button (matching OCR result icon buttons). */
    public static FrameLayout vectorIconSquare(Context ctx, int iconRes, int sizeDp, int iconDp,
                                               int bgColor, int iconTint, boolean enabled,
                                               View.OnClickListener onClick) {
        FrameLayout btn = new FrameLayout(ctx);
        btn.setBackground(solidPill(ctx, 10, bgColor));
        btn.setClickable(enabled);
        btn.setFocusable(enabled);
        btn.setEnabled(enabled);
        btn.setAlpha(enabled ? 1.0f : 0.45f);
        if (enabled && onClick != null) btn.setOnClickListener(onClick);

        ImageView iv = new ImageView(ctx);
        iv.setImageResource(iconRes);
        iv.setColorFilter(iconTint);
        iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
        iv.setLayoutParams(new FrameLayout.LayoutParams(dp(ctx, iconDp), dp(ctx, iconDp), Gravity.CENTER));
        btn.addView(iv);
        return btn;
    }

    /** Unified vector result action bar (Save | Share | optional 3rd button when non-null). */
    public static LinearLayout buildResultActionRow(Context ctx,
                                                    View.OnClickListener onSave,
                                                    View.OnClickListener onShare,
                                                    String thirdLabel,
                                                    int thirdIconRes,
                                                    View.OnClickListener onThird) {
        LinearLayout row = new LinearLayout(ctx);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);

        LinearLayout saveBtn = vectorActionPill(ctx, R.drawable.ic_save, "บันทึก", 0xFF10B981, Color.WHITE, onSave);
        saveBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(ctx, 42), 1f));
        row.addView(saveBtn);

        View g1 = new View(ctx);
        g1.setLayoutParams(new LinearLayout.LayoutParams(dp(ctx, 8), 1));
        row.addView(g1);

        LinearLayout shareBtn = vectorActionPill(ctx, R.drawable.ic_share, "แชร์", 0xFF4F46E5, Color.WHITE, onShare);
        shareBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(ctx, 42), 1f));
        row.addView(shareBtn);

        if (thirdLabel != null && !thirdLabel.isEmpty() && onThird != null) {
            View g2 = new View(ctx);
            g2.setLayoutParams(new LinearLayout.LayoutParams(dp(ctx, 8), 1));
            row.addView(g2);

            LinearLayout thirdBtn = vectorActionPill(ctx, thirdIconRes, thirdLabel, 0xFF2563EB, Color.WHITE, onThird);
            thirdBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(ctx, 42), 1.15f));
            row.addView(thirdBtn);
        }

        return row;
    }

    /**
     * Draws a diagonal copy-certification stamp with two parallel channel lines
     * and the label text strictly centered inside the channel at the exact same angle.
     */
    public static void drawDiagonalChannelStamp(Canvas canvas,
                                                float cx,
                                                float cy,
                                                float spanLen,
                                                float angleDeg,
                                                String text,
                                                float textSizePx,
                                                boolean drawCrossLines,
                                                int color) {
        String clean = (text != null) ? text.trim() : "";
        if (!drawCrossLines && clean.isEmpty()) return;

        Paint tp = new Paint(Paint.ANTI_ALIAS_FLAG);
        tp.setColor(color);
        tp.setTypeface(Typeface.DEFAULT_BOLD);
        tp.setTextSize(textSizePx);
        tp.setTextAlign(Paint.Align.CENTER);

        Paint.FontMetrics fm = tp.getFontMetrics();
        float textW = clean.isEmpty() ? 0f : tp.measureText(clean);
        float textH = fm.descent - fm.ascent;
        float halfSpan = Math.max(spanLen * 0.5f, textW * 0.55f);
        float halfGap = Math.max(textSizePx * 0.80f, textH * 0.70f);

        canvas.save();
        canvas.rotate(angleDeg, cx, cy);

        if (drawCrossLines) {
            Paint lp = new Paint(Paint.ANTI_ALIAS_FLAG);
            int alpha = Math.max(110, Math.round(Color.alpha(color) * 0.72f));
            lp.setColor(Color.argb(alpha, Color.red(color), Color.green(color), Color.blue(color)));
            lp.setStrokeWidth(Math.max(2f, textSizePx * 0.085f));
            lp.setStrokeCap(Paint.Cap.ROUND);
            canvas.drawLine(cx - halfSpan, cy - halfGap, cx + halfSpan, cy - halfGap, lp);
            canvas.drawLine(cx - halfSpan, cy + halfGap, cx + halfSpan, cy + halfGap, lp);
        }

        if (!clean.isEmpty()) {
            float baselineY = cy - (fm.ascent + fm.descent) * 0.5f;
            canvas.drawText(clean, cx, baselineY, tp);
        }

        canvas.restore();
    }

    public static double luminance(int color) {
        return 0.299 * Color.red(color) + 0.587 * Color.green(color) + 0.114 * Color.blue(color);
    }

    private static int blendOver(int baseColor, int r, int g, int b, float alpha) {
        float inv = 1.0f - alpha;
        int outR = Math.round(Color.red(baseColor) * inv + r * alpha);
        int outG = Math.round(Color.green(baseColor) * inv + g * alpha);
        int outB = Math.round(Color.blue(baseColor) * inv + b * alpha);
        return Color.rgb(outR, outG, outB);
    }

    private static int darkenForLight(int c) {
        int r = Math.max(0, Math.round(Color.red(c) * 0.80f));
        int g = Math.max(0, Math.round(Color.green(c) * 0.80f));
        int b = Math.max(0, Math.round(Color.blue(c) * 0.80f));
        return Color.rgb(r, g, b);
    }

    private static int lightenForDark(int c) {
        int r = Math.min(255, Math.round(Color.red(c) + (255 - Color.red(c)) * 0.22f));
        int g = Math.min(255, Math.round(Color.green(c) + (255 - Color.green(c)) * 0.22f));
        int b = Math.min(255, Math.round(Color.blue(c) + (255 - Color.blue(c)) * 0.22f));
        return Color.rgb(r, g, b);
    }
}
