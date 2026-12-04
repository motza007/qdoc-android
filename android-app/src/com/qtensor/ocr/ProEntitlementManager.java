package com.qtensor.ocr;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.Window;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

/**
 * Manages Pro entitlement state (Lifetime unlock ฿99 launch promo) & Trial feature gates.
 * Trial limits: max 1 saved ID card, max 1 saved signature, Share locked, and Pro feature gates.
 */
public final class ProEntitlementManager {

    public static final String SKU_PRO_UNLOCK = "qtensor_ocr_pro_lifetime";
    public static final String PRICE_DISPLAY = "฿99";
    public static final String REGULAR_PRICE_DISPLAY = "฿199";
    public static final int TRIAL_MAX_SAVED_CARDS = 1;
    public static final int TRIAL_MAX_SAVED_SIGS = 1;

    private static final String PREFS = "qtensor_pro_prefs";
    private static final String KEY_IS_PRO = "is_pro_lifetime";
    private static final String KEY_UNLOCK_TS = "unlock_ts_ms";

    private final Context ctx;

    public ProEntitlementManager(Context ctx) {
        this.ctx = ctx.getApplicationContext();
    }

    public boolean isPro() {
        return isPro(ctx);
    }

    public static boolean isPro(Context ctx) {
        if (ctx == null) return false;
        SharedPreferences sp = ctx.getApplicationContext().getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        return sp.getBoolean(KEY_IS_PRO, false);
    }

    public void unlockProLocal() {
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_IS_PRO, true)
                .putLong(KEY_UNLOCK_TS, System.currentTimeMillis())
                .apply();
    }

    public void resetProLocal() {
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit()
                .putBoolean(KEY_IS_PRO, false)
                .apply();
    }

    /** Blocks Share actions when in Trial mode and prompts the user with a bottom Pro upgrade sheet. */
    public static boolean requireProForShare(Activity act) {
        if (act == null) return false;
        if (isPro(act)) return true;
        showProUpgradeBottomSheet(act, "โหมดทดลองใช้ไม่สามารถแชร์ไฟล์ได้ อัปเกรดเป็น Pro เพื่อปลดล็อกการแชร์ทุกฟังก์ชัน", null);
        return false;
    }

    public static void showProUpgradeBottomSheet(Activity act, String reason, Runnable onUnlocked) {
        if (act == null || act.isFinishing()) return;
        int dp8 = LiquidGlass.dp(act, 8);
        int dp12 = LiquidGlass.dp(act, 12);
        int dp16 = LiquidGlass.dp(act, 16);

        LinearLayout body = new LinearLayout(act);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setBackground(LiquidGlass.surface(act, 20, true, 0xFFD97706, false));
        body.setPadding(dp16, dp16, dp16, dp16);

        LinearLayout topRow = new LinearLayout(act);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.setGravity(Gravity.CENTER_VERTICAL);

        FrameLayout crownWell = LiquidGlass.iconWell(act, R.drawable.ic_crown, 40, 20, 0xFFD97706, true);
        LinearLayout.LayoutParams cwLp = new LinearLayout.LayoutParams(
                LiquidGlass.dp(act, 40), LiquidGlass.dp(act, 40));
        cwLp.rightMargin = LiquidGlass.dp(act, 10);
        crownWell.setLayoutParams(cwLp);
        topRow.addView(crownWell);

        LinearLayout titleCol = new LinearLayout(act);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        titleCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView titleTv = new TextView(act);
        titleTv.setText("ปลดล็อก QDoc Pro (" + PRICE_DISPLAY + " · โปรเปิดตัว)");
        titleTv.setTextColor(0xFF0F172A);
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 15.5f);
        titleTv.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(titleTv);

        LinearLayout priceRow = new LinearLayout(act);
        priceRow.setOrientation(LinearLayout.HORIZONTAL);
        priceRow.setGravity(Gravity.CENTER_VERTICAL);

        TextView regPriceTv = new TextView(act);
        regPriceTv.setText("ปกติ " + REGULAR_PRICE_DISPLAY);
        regPriceTv.setTextColor(0xFF94A3B8);
        regPriceTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        regPriceTv.setPaintFlags(regPriceTv.getPaintFlags() | Paint.STRIKE_THRU_TEXT_FLAG);
        LinearLayout.LayoutParams rpLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        rpLp.rightMargin = LiquidGlass.dp(act, 6);
        regPriceTv.setLayoutParams(rpLp);
        priceRow.addView(regPriceTv);

        TextView promoPriceTv = new TextView(act);
        promoPriceTv.setText("เหลือ " + PRICE_DISPLAY + " ตลอดชีพ");
        promoPriceTv.setTextColor(0xFF059669);
        promoPriceTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        promoPriceTv.setTypeface(Typeface.DEFAULT_BOLD);
        priceRow.addView(promoPriceTv);
        titleCol.addView(priceRow);

        TextView reasonTv = new TextView(act);
        reasonTv.setText(reason != null ? reason : "ปลดล็อกฟีเจอร์ระดับ Pro ถาวร");
        reasonTv.setTextColor(0xFF475569);
        reasonTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        titleCol.addView(reasonTv);
        topRow.addView(titleCol);
        body.addView(topRow);

        TextView perkTv = new TextView(act);
        perkTv.setText("แชร์ไฟล์ได้ทุกฟังก์ชัน · บันทึก Word/Excel และ PDF หลายหน้า · AI เบลอข้อมูล PDPA · ตั้งรหัสผ่าน PDF 128-bit · เก็บบัตรและลายเซ็นไม่จำกัด");
        perkTv.setTextColor(0xFF334155);
        perkTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        perkTv.setBackground(LiquidGlass.solidPill(act, 12, 0xFFFEF3C7));
        perkTv.setPadding(dp12, LiquidGlass.dp(act, 10), dp12, LiquidGlass.dp(act, 10));
        LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        pLp.topMargin = dp12;
        pLp.bottomMargin = dp12;
        perkTv.setLayoutParams(pLp);
        body.addView(perkTv);

        final AlertDialog[] dlgRef = new AlertDialog[1];
        LinearLayout unlockBtn = LiquidGlass.vectorActionPill(
                act, R.drawable.ic_crown, "ปลดล็อก Pro ถาวร " + PRICE_DISPLAY + " (ปกติ " + REGULAR_PRICE_DISPLAY + ")",
                0xFF10B981, Color.WHITE, v -> {
                    new ProEntitlementManager(act).unlockProLocal();
                    Toast.makeText(act, "ปลดล็อก QDoc Pro ถาวรสำเร็จ", Toast.LENGTH_SHORT).show();
                    if (dlgRef[0] != null) dlgRef[0].dismiss();
                    if (onUnlocked != null) onUnlocked.run();
                });
        unlockBtn.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LiquidGlass.dp(act, 44)));
        body.addView(unlockBtn);

        TextView laterTv = new TextView(act);
        laterTv.setText("ไว้ทีหลัง (ใช้งานโหมดทดลองใช้ต่อ)");
        laterTv.setTextColor(0xFF64748B);
        laterTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        laterTv.setTypeface(Typeface.DEFAULT_BOLD);
        laterTv.setGravity(Gravity.CENTER);
        laterTv.setPadding(0, LiquidGlass.dp(act, 10), 0, LiquidGlass.dp(act, 2));
        laterTv.setOnClickListener(v -> {
            if (dlgRef[0] != null) dlgRef[0].dismiss();
        });
        body.addView(laterTv);

        FrameLayout wrap = new FrameLayout(act);
        wrap.setPadding(dp12, dp8, dp12, LiquidGlass.dp(act, 14));
        wrap.addView(body);

        AlertDialog dlg = new AlertDialog.Builder(act).setView(wrap).create();
        dlgRef[0] = dlg;
        dlg.show();
        if (dlg.getWindow() != null) {
            Window win = dlg.getWindow();
            win.setBackgroundDrawableResource(android.R.color.transparent);
            win.setGravity(Gravity.BOTTOM);
            win.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
        }
    }
}
