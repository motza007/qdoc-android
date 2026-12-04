package com.qtensor.ocr;

import android.app.Activity;
import android.app.KeyguardManager;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.text.Editable;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/**
 * Single-purpose Personal Documents Vault & History activity ("เอกสารส่วนตัว"):
 * - Tab 0 (ที่บันทึกไว้): Saved ID Cards (reuse in IdCardScanActivity for different transactions) & Saved Signatures
 * - Tab 1 (ประวัติ): Searchable history of recent OCR & PDF/Word/Excel documents
 */
public class RecentDocsActivity extends Activity {

    private static final int REQ_UNLOCK_VAULT = 901;

    private static final int TEXT_PRIMARY = 0xFF0F172A;
    private static final int TEXT_SECONDARY = 0xFF64748B;
    private static final int ACCENT_BLUE = 0xFF2563EB;
    private static final int ACCENT_EMERALD = 0xFF059669;
    private static final int ACCENT_INDIGO = 0xFF4F46E5;
    private static final int ACCENT_AMBER = 0xFFD97706;
    private static final int ACCENT_RED = 0xFFDC2626;
    private static final int BG_SOFT = 0xFFF1F5F9;

    private int activeTab = 0; // 0 = ที่บันทึกไว้, 1 = ประวัติ
    private boolean vaultUnlocked = false;
    private final List<PersonalVaultStore.SavedCard> savedCards = new ArrayList<>();
    private final List<PersonalVaultStore.SavedSignature> savedSigs = new ArrayList<>();
    private final List<RecentDocsStore.Entry> allEntries = new ArrayList<>();
    private String searchQuery = "";

    private LinearLayout clearTopWrap;
    private LinearLayout tabBarWrap;
    private LinearLayout searchBarContainer;
    private LinearLayout listContainer;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackground(LiquidGlass.canvasBackdrop(true));
        root.setFitsSystemWindows(true);

        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(dp(14), dp(12), dp(14), dp(8));

        TextView backBtn = makePillText("← กลับ", BG_SOFT, TEXT_PRIMARY);
        backBtn.setOnClickListener(v -> finish());
        topBar.addView(backBtn);

        TextView titleTv = new TextView(this);
        titleTv.setText("เอกสารส่วนตัว");
        titleTv.setTextColor(TEXT_PRIMARY);
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 17f);
        titleTv.setTypeface(Typeface.DEFAULT_BOLD);
        titleTv.setGravity(Gravity.CENTER);
        titleTv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        topBar.addView(titleTv);

        clearTopWrap = new LinearLayout(this);
        clearTopWrap.setOrientation(LinearLayout.HORIZONTAL);
        topBar.addView(clearTopWrap);
        root.addView(topBar);

        tabBarWrap = new LinearLayout(this);
        tabBarWrap.setOrientation(LinearLayout.HORIZONTAL);
        tabBarWrap.setBackground(LiquidGlass.segmentedTrack(this, 14, true));
        tabBarWrap.setPadding(dp(4), dp(4), dp(4), dp(4));
        LinearLayout.LayoutParams tbLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        tbLp.leftMargin = dp(16);
        tbLp.rightMargin = dp(16);
        tbLp.bottomMargin = dp(8);
        tabBarWrap.setLayoutParams(tbLp);
        root.addView(tabBarWrap);

        searchBarContainer = new LinearLayout(this);
        searchBarContainer.setOrientation(LinearLayout.HORIZONTAL);
        searchBarContainer.setGravity(Gravity.CENTER_VERTICAL);
        searchBarContainer.setBackground(LiquidGlass.surface(this, 14, true, 0, false));
        searchBarContainer.setPadding(dp(12), dp(4), dp(12), dp(4));
        LinearLayout.LayoutParams swLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        swLp.leftMargin = dp(16);
        swLp.rightMargin = dp(16);
        swLp.bottomMargin = dp(8);
        searchBarContainer.setLayoutParams(swLp);

        ImageView searchIc = LiquidGlass.icon(this, R.drawable.ic_lg_search, 18, TEXT_SECONDARY);
        LinearLayout.LayoutParams siLp = new LinearLayout.LayoutParams(dp(18), dp(18));
        siLp.rightMargin = dp(8);
        searchIc.setLayoutParams(siLp);
        searchBarContainer.addView(searchIc);

        EditText et = new EditText(this);
        et.setSingleLine(true);
        et.setHint("ค้นหาชื่อไฟล์ หรือคำที่เคยสแกน OCR...");
        et.setBackground(null);
        et.setTextColor(TEXT_PRIMARY);
        et.setHintTextColor(TEXT_SECONDARY);
        et.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
        et.setPadding(0, dp(8), 0, dp(8));
        et.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        et.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            @Override public void onTextChanged(CharSequence s, int start, int before, int count) {}
            @Override public void afterTextChanged(Editable s) {
                searchQuery = s.toString().trim().toLowerCase(Locale.ROOT);
                if (activeTab == 1) renderHistoryTab();
            }
        });
        searchBarContainer.addView(et);
        root.addView(searchBarContainer);

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        listContainer = new LinearLayout(this);
        listContainer.setOrientation(LinearLayout.VERTICAL);
        listContainer.setPadding(dp(16), dp(4), dp(16), dp(24));
        scroll.addView(listContainer);
        root.addView(scroll);

        setContentView(root);
        vaultUnlocked = !PersonalVaultStore.isVaultLockEnabled(this);
        reloadAll();
        if (!vaultUnlocked) {
            launchDeviceCredentialUnlock();
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        reloadAll();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_UNLOCK_VAULT) {
            if (resultCode == RESULT_OK) {
                vaultUnlocked = true;
                renderUi();
            } else {
                Toast.makeText(this, "กรุณายืนยันตัวตนเพื่อเปิดเอกสารส่วนตัว", Toast.LENGTH_SHORT).show();
            }
        }
    }

    @SuppressWarnings("deprecation")
    private void launchDeviceCredentialUnlock() {
        KeyguardManager km = (KeyguardManager) getSystemService(Context.KEYGUARD_SERVICE);
        if (km == null || !km.isDeviceSecure()) {
            vaultUnlocked = true;
            PersonalVaultStore.setVaultLockEnabled(this, false);
            renderUi();
            return;
        }
        Intent intent = km.createConfirmDeviceCredentialIntent(
                "ปลดล็อกเอกสารส่วนตัว",
                "ยืนยันตัวตนด้วยลายนิ้วมือ หรือ PIN / รหัสผ่านหน้าจอ");
        if (intent != null) {
            startActivityForResult(intent, REQ_UNLOCK_VAULT);
        } else {
            vaultUnlocked = true;
            renderUi();
        }
    }

    private int dp(int v) {
        return LiquidGlass.dp(this, v);
    }

    private void reloadAll() {
        savedCards.clear();
        savedCards.addAll(PersonalVaultStore.loadCards(this));
        savedSigs.clear();
        savedSigs.addAll(PersonalVaultStore.loadSignatures(this));
        allEntries.clear();
        allEntries.addAll(RecentDocsStore.loadAll(this));
        renderUi();
    }

    private TextView makePillText(String label, int bgCol, int textCol) {
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(textCol);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setBackground(LiquidGlass.solidPill(this, 12, bgCol));
        tv.setPadding(dp(12), dp(7), dp(12), dp(7));
        return tv;
    }

    private void renderUi() {
        if (PersonalVaultStore.isVaultLockEnabled(this) && !vaultUnlocked) {
            clearTopWrap.removeAllViews();
            View sp = new View(this);
            sp.setLayoutParams(new LinearLayout.LayoutParams(dp(58), 1));
            clearTopWrap.addView(sp);
            tabBarWrap.setVisibility(View.GONE);
            searchBarContainer.setVisibility(View.GONE);

            listContainer.removeAllViews();
            LinearLayout lockCard = new LinearLayout(this);
            lockCard.setOrientation(LinearLayout.VERTICAL);
            lockCard.setGravity(Gravity.CENTER_HORIZONTAL);
            lockCard.setBackground(LiquidGlass.surface(this, 18, true, ACCENT_INDIGO, false));
            lockCard.setPadding(dp(20), dp(32), dp(20), dp(26));

            FrameLayout well = LiquidGlass.iconWell(this, R.drawable.ic_shield_lock, 54, 27, ACCENT_INDIGO, true);
            LinearLayout.LayoutParams wLp = new LinearLayout.LayoutParams(dp(54), dp(54));
            wLp.bottomMargin = dp(14);
            well.setLayoutParams(wLp);
            lockCard.addView(well);

            TextView t = new TextView(this);
            t.setText("เอกสารส่วนตัวถูกล็อก");
            t.setTextColor(TEXT_PRIMARY);
            t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 16.5f);
            t.setTypeface(Typeface.DEFAULT_BOLD);
            lockCard.addView(t);

            TextView s = new TextView(this);
            s.setText("ยืนยันตัวตนด้วยลายนิ้วมือ หรือรหัสล็อกหน้าจอเพื่อเข้าถึงบัตรและลายเซ็นของคุณ");
            s.setTextColor(TEXT_SECONDARY);
            s.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12.5f);
            s.setGravity(Gravity.CENTER);
            s.setPadding(0, dp(6), 0, dp(18));
            lockCard.addView(s);

            LinearLayout unlockBtn = LiquidGlass.vectorActionPill(
                    this, R.drawable.ic_shield_lock, "ปลดล็อกด้วยสแกนนิ้ว / PIN",
                    ACCENT_INDIGO, Color.WHITE, v -> launchDeviceCredentialUnlock());
            unlockBtn.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(46)));
            lockCard.addView(unlockBtn);

            listContainer.addView(lockCard);
            return;
        }

        tabBarWrap.setVisibility(View.VISIBLE);
        clearTopWrap.removeAllViews();
        if (activeTab == 1) {
            TextView clearBtn = makePillText("ล้างประวัติ", 0xFFFEF2F2, ACCENT_RED);
            clearBtn.setOnClickListener(v -> {
                RecentDocsStore.clearAll(this);
                reloadAll();
            });
            clearTopWrap.addView(clearBtn);
        } else {
            View sp = new View(this);
            sp.setLayoutParams(new LinearLayout.LayoutParams(dp(58), 1));
            clearTopWrap.addView(sp);
        }

        tabBarWrap.removeAllViews();
        String[] tabLabels = new String[]{"ที่บันทึกไว้", "ประวัติ"};
        for (int i = 0; i < tabLabels.length; i++) {
            final int idx = i;
            boolean sel = (activeTab == i);
            TextView tv = new TextView(this);
            tv.setText(tabLabels[i]);
            tv.setGravity(Gravity.CENTER);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13f);
            tv.setTypeface(sel ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
            tv.setTextColor(sel ? TEXT_PRIMARY : TEXT_SECONDARY);
            if (sel) tv.setBackground(LiquidGlass.segmentedThumb(this, 11, true));
            tv.setPadding(dp(8), dp(9), dp(8), dp(9));
            tv.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            tv.setOnClickListener(v -> {
                if (activeTab != idx) {
                    activeTab = idx;
                    renderUi();
                }
            });
            tabBarWrap.addView(tv);
        }

        searchBarContainer.setVisibility(activeTab == 1 ? View.VISIBLE : View.GONE);
        if (activeTab == 0) {
            renderSavedVaultTab();
        } else {
            renderHistoryTab();
        }
    }

    private void renderSavedVaultTab() {
        listContainer.removeAllViews();
        SimpleDateFormat fmt = new SimpleDateFormat("dd/MM/yy HH:mm", Locale.US);

        // Security Lock Card (Fingerprint / PIN)
        boolean lockOn = PersonalVaultStore.isVaultLockEnabled(this);
        LinearLayout secCard = new LinearLayout(this);
        secCard.setOrientation(LinearLayout.HORIZONTAL);
        secCard.setGravity(Gravity.CENTER_VERTICAL);
        secCard.setBackground(LiquidGlass.surface(this, 16, true, lockOn ? ACCENT_INDIGO : 0, false));
        secCard.setPadding(dp(12), dp(12), dp(12), dp(12));
        LinearLayout.LayoutParams scLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        scLp.bottomMargin = dp(12);
        secCard.setLayoutParams(scLp);

        FrameLayout lockWell = LiquidGlass.iconWell(this, R.drawable.ic_shield_lock, 38, 19,
                lockOn ? ACCENT_INDIGO : TEXT_SECONDARY, true);
        LinearLayout.LayoutParams lwLp = new LinearLayout.LayoutParams(dp(38), dp(38));
        lwLp.rightMargin = dp(10);
        lockWell.setLayoutParams(lwLp);
        secCard.addView(lockWell);

        LinearLayout secCol = new LinearLayout(this);
        secCol.setOrientation(LinearLayout.VERTICAL);
        secCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView secT = new TextView(this);
        secT.setText("ล็อกด้วยสแกนนิ้ว / PIN");
        secT.setTextColor(TEXT_PRIMARY);
        secT.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
        secT.setTypeface(Typeface.DEFAULT_BOLD);
        secCol.addView(secT);

        TextView secS = new TextView(this);
        secS.setText(lockOn ? "เปิดใช้งาน: ขอยืนยันตัวตนทุกครั้งที่เปิดหน้านี้" : "ปกป้องสำเนาบัตรและลายเซ็นส่วนตัว");
        secS.setTextColor(TEXT_SECONDARY);
        secS.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
        secCol.addView(secS);
        secCard.addView(secCol);

        TextView lockPill = makePillText(
                lockOn ? "เปิด" : "ปิด",
                lockOn ? 0xFFEEF2FF : BG_SOFT,
                lockOn ? ACCENT_INDIGO : TEXT_SECONDARY);
        lockPill.setOnClickListener(v -> {
            if (lockOn) {
                PersonalVaultStore.setVaultLockEnabled(this, false);
                renderUi();
            } else {
                KeyguardManager km = (KeyguardManager) getSystemService(Context.KEYGUARD_SERVICE);
                if (km == null || !km.isDeviceSecure()) {
                    Toast.makeText(this, "เครื่องนี้ยังไม่ได้ตั้ง PIN หรือสแกนลายนิ้วมือในระบบ", Toast.LENGTH_LONG).show();
                    return;
                }
                PersonalVaultStore.setVaultLockEnabled(this, true);
                vaultUnlocked = true;
                Toast.makeText(this, "เปิดระบบล็อกเอกสารส่วนตัวแล้ว", Toast.LENGTH_SHORT).show();
                renderUi();
            }
        });
        secCard.addView(lockPill);
        listContainer.addView(secCard);

        // Section 1: Saved ID Cards
        LinearLayout cardHdr = new LinearLayout(this);
        cardHdr.setOrientation(LinearLayout.HORIZONTAL);
        cardHdr.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams chLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        chLp.bottomMargin = dp(8);
        cardHdr.setLayoutParams(chLp);

        boolean isPro = ProEntitlementManager.isPro(this);
        TextView cardsTitle = new TextView(this);
        cardsTitle.setText(isPro
                ? ("บัตรที่บันทึกไว้ (" + savedCards.size() + ")")
                : ("บัตรที่บันทึกไว้ (" + savedCards.size() + "/" + ProEntitlementManager.TRIAL_MAX_SAVED_CARDS + " · ทดลองใช้)"));
        cardsTitle.setTextColor(TEXT_PRIMARY);
        cardsTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        cardsTitle.setTypeface(Typeface.DEFAULT_BOLD);
        cardsTitle.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        cardHdr.addView(cardsTitle);

        TextView addCardBtn = makePillText("+ เพิ่มบัตร", 0xFFEFF6FF, ACCENT_BLUE);
        addCardBtn.setPadding(dp(10), dp(5), dp(10), dp(5));
        addCardBtn.setOnClickListener(v -> startActivity(new Intent(this, IdCardScanActivity.class)));
        cardHdr.addView(addCardBtn);
        listContainer.addView(cardHdr);

        if (savedCards.isEmpty()) {
            listContainer.addView(buildEmptyCard(
                    R.drawable.ic_lg_idcard,
                    ACCENT_EMERALD,
                    "ยังไม่มีบัตรที่บันทึกไว้",
                    "บันทึกบัตรประชาชน/ใบขับขี่จากเมนู สแกนบัตร 2 หน้า เพื่อเรียกมาขีดคร่อมธุรกรรมใหม่ได้ตลอด"));
        } else {
            for (PersonalVaultStore.SavedCard c : savedCards) {
                LinearLayout card = new LinearLayout(this);
                card.setOrientation(LinearLayout.HORIZONTAL);
                card.setGravity(Gravity.CENTER_VERTICAL);
                card.setBackground(LiquidGlass.surface(this, 16, true, 0, false));
                card.setPadding(dp(12), dp(12), dp(12), dp(12));
                LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                clp.bottomMargin = dp(10);
                card.setLayoutParams(clp);

                if (!c.frontPath.isEmpty() && new File(c.frontPath).exists()) {
                    ImageView iv = new ImageView(this);
                    Bitmap tb = BitmapFactory.decodeFile(c.frontPath);
                    if (tb != null) iv.setImageBitmap(tb);
                    iv.setScaleType(ImageView.ScaleType.CENTER_CROP);
                    iv.setBackground(LiquidGlass.solidPill(this, 8, BG_SOFT));
                    iv.setClipToOutline(true);
                    LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(dp(64), dp(42));
                    ilp.rightMargin = dp(10);
                    iv.setLayoutParams(ilp);
                    card.addView(iv);
                } else {
                    FrameLayout well = LiquidGlass.iconWell(this, R.drawable.ic_lg_idcard, 40, 20, ACCENT_EMERALD, true);
                    LinearLayout.LayoutParams wLp = new LinearLayout.LayoutParams(dp(40), dp(40));
                    wLp.rightMargin = dp(10);
                    well.setLayoutParams(wLp);
                    card.addView(well);
                }

                LinearLayout infoCol = new LinearLayout(this);
                infoCol.setOrientation(LinearLayout.VERTICAL);
                infoCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

                TextView t = new TextView(this);
                t.setText(c.name);
                t.setTextColor(TEXT_PRIMARY);
                t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
                t.setTypeface(Typeface.DEFAULT_BOLD);
                infoCol.addView(t);

                String meta = (!c.frontPath.isEmpty() && !c.backPath.isEmpty() ? "หน้า + หลัง" : "1 ด้าน")
                        + (c.updatedMs > 0 ? (" · " + fmt.format(new Date(c.updatedMs))) : "");
                TextView m = new TextView(this);
                m.setText(meta);
                m.setTextColor(TEXT_SECONDARY);
                m.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
                infoCol.addView(m);
                card.addView(infoCol);

                TextView useBtn = makePillText("ใช้ทำสำเนา", 0xFFEFF6FF, ACCENT_BLUE);
                useBtn.setPadding(dp(10), dp(6), dp(10), dp(6));
                useBtn.setOnClickListener(v -> {
                    Intent i = new Intent(this, IdCardScanActivity.class);
                    i.putExtra(IdCardScanActivity.EXTRA_SAVED_CARD_ID, c.id);
                    startActivity(i);
                });
                card.addView(useBtn);

                FrameLayout delBtn = LiquidGlass.vectorIconSquare(
                        this, R.drawable.ic_close, 30, 15, 0xFFFEF2F2, ACCENT_RED, true, v -> {
                            PersonalVaultStore.deleteCard(this, c.id);
                            reloadAll();
                        });
                LinearLayout.LayoutParams dLp = new LinearLayout.LayoutParams(dp(30), dp(30));
                dLp.leftMargin = dp(6);
                delBtn.setLayoutParams(dLp);
                card.addView(delBtn);

                listContainer.addView(card);
            }
        }

        // Section 2: Saved Signatures
        LinearLayout sigHdr = new LinearLayout(this);
        sigHdr.setOrientation(LinearLayout.HORIZONTAL);
        sigHdr.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams shLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        shLp.topMargin = dp(10);
        shLp.bottomMargin = dp(8);
        sigHdr.setLayoutParams(shLp);

        TextView sigsTitle = new TextView(this);
        sigsTitle.setText(isPro
                ? ("ลายเซ็นที่บันทึกไว้ (" + savedSigs.size() + ")")
                : ("ลายเซ็นที่บันทึกไว้ (" + savedSigs.size() + "/" + ProEntitlementManager.TRIAL_MAX_SAVED_SIGS + " · ทดลองใช้)"));
        sigsTitle.setTextColor(TEXT_PRIMARY);
        sigsTitle.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        sigsTitle.setTypeface(Typeface.DEFAULT_BOLD);
        sigsTitle.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        sigHdr.addView(sigsTitle);

        TextView signPageBtn = makePillText("+ เซ็นเอกสาร", 0xFFEFF6FF, ACCENT_INDIGO);
        signPageBtn.setPadding(dp(10), dp(5), dp(10), dp(5));
        signPageBtn.setOnClickListener(v -> startActivity(new Intent(this, PdfSignWatermarkActivity.class)));
        sigHdr.addView(signPageBtn);
        listContainer.addView(sigHdr);

        if (savedSigs.isEmpty()) {
            listContainer.addView(buildEmptyCard(
                    R.drawable.ic_lg_sign,
                    ACCENT_INDIGO,
                    "ยังไม่มีลายเซ็นที่บันทึกไว้",
                    "วาดและบันทึกลายเซ็นจากหน้า เซ็น & ลายน้ำ หรือ สแกนบัตร เพื่อนำมาใช้ซ้ำได้ทุกเอกสาร"));
        } else {
            for (PersonalVaultStore.SavedSignature s : savedSigs) {
                LinearLayout card = new LinearLayout(this);
                card.setOrientation(LinearLayout.HORIZONTAL);
                card.setGravity(Gravity.CENTER_VERTICAL);
                card.setBackground(LiquidGlass.surface(this, 16, true, s.isDefault ? ACCENT_BLUE : 0, false));
                card.setPadding(dp(12), dp(12), dp(12), dp(12));
                LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                clp.bottomMargin = dp(10);
                card.setLayoutParams(clp);

                if (!s.imagePath.isEmpty() && new File(s.imagePath).exists()) {
                    ImageView iv = new ImageView(this);
                    Bitmap sb = BitmapFactory.decodeFile(s.imagePath);
                    if (sb != null) iv.setImageBitmap(sb);
                    iv.setBackgroundColor(Color.WHITE);
                    iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                    LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(dp(74), dp(38));
                    ilp.rightMargin = dp(10);
                    iv.setLayoutParams(ilp);
                    card.addView(iv);
                }

                LinearLayout infoCol = new LinearLayout(this);
                infoCol.setOrientation(LinearLayout.VERTICAL);
                infoCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

                TextView t = new TextView(this);
                t.setText(s.name);
                t.setTextColor(TEXT_PRIMARY);
                t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
                t.setTypeface(Typeface.DEFAULT_BOLD);
                infoCol.addView(t);

                TextView st = new TextView(this);
                st.setText(s.isDefault ? "ลายเซ็นหลัก" : "สำรอง");
                st.setTextColor(s.isDefault ? ACCENT_BLUE : TEXT_SECONDARY);
                st.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
                infoCol.addView(st);
                card.addView(infoCol);

                if (!s.isDefault) {
                    TextView defBtn = makePillText("ตั้งเป็นหลัก", 0xFFEFF6FF, ACCENT_BLUE);
                    defBtn.setPadding(dp(10), dp(6), dp(10), dp(6));
                    defBtn.setOnClickListener(v -> {
                        PersonalVaultStore.setDefaultSignature(this, s.id);
                        reloadAll();
                    });
                    card.addView(defBtn);
                }

                FrameLayout delBtn = LiquidGlass.vectorIconSquare(
                        this, R.drawable.ic_close, 30, 15, 0xFFFEF2F2, ACCENT_RED, true, v -> {
                            PersonalVaultStore.deleteSignature(this, s.id);
                            reloadAll();
                        });
                LinearLayout.LayoutParams dLp = new LinearLayout.LayoutParams(dp(30), dp(30));
                dLp.leftMargin = dp(6);
                delBtn.setLayoutParams(dLp);
                card.addView(delBtn);

                listContainer.addView(card);
            }
        }
    }

    private LinearLayout buildEmptyCard(int iconRes, int accent, String title, String desc) {
        LinearLayout empty = new LinearLayout(this);
        empty.setOrientation(LinearLayout.VERTICAL);
        empty.setGravity(Gravity.CENTER_HORIZONTAL);
        empty.setBackground(LiquidGlass.surface(this, 16, true, 0, false));
        empty.setPadding(dp(16), dp(20), dp(16), dp(18));
        LinearLayout.LayoutParams elp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        elp.bottomMargin = dp(10);
        empty.setLayoutParams(elp);

        FrameLayout well = LiquidGlass.iconWell(this, iconRes, 42, 21, accent, true);
        LinearLayout.LayoutParams wLp = new LinearLayout.LayoutParams(dp(42), dp(42));
        wLp.bottomMargin = dp(10);
        well.setLayoutParams(wLp);
        empty.addView(well);

        TextView t = new TextView(this);
        t.setText(title);
        t.setTextColor(TEXT_PRIMARY);
        t.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 14f);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        empty.addView(t);

        TextView s = new TextView(this);
        s.setText(desc);
        s.setTextColor(TEXT_SECONDARY);
        s.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 12f);
        s.setGravity(Gravity.CENTER);
        s.setPadding(0, dp(4), 0, 0);
        empty.addView(s);
        return empty;
    }

    private void renderHistoryTab() {
        listContainer.removeAllViews();

        List<RecentDocsStore.Entry> filtered = new ArrayList<>();
        for (RecentDocsStore.Entry e : allEntries) {
            if (searchQuery.isEmpty()) {
                filtered.add(e);
            } else {
                String hay = (e.title + "\n" + e.toolType + "\n" + e.summary + "\n" + e.searchText)
                        .toLowerCase(Locale.ROOT);
                if (hay.contains(searchQuery)) {
                    filtered.add(e);
                }
            }
        }

        if (filtered.isEmpty()) {
            listContainer.addView(buildEmptyCard(
                    R.drawable.ic_lg_history,
                    ACCENT_BLUE,
                    allEntries.isEmpty() ? "ยังไม่มีประวัติเอกสาร" : "ไม่พบเอกสารที่ค้นหา",
                    allEntries.isEmpty()
                            ? "เอกสารที่คุณสแกน OCR แปลงเป็น Word/Excel หรือจัดการ PDF จะถูกบันทึกไว้ที่นี่โดยอัตโนมัติ"
                            : "ลองเปลี่ยนคำค้นหาใหม่"));
            return;
        }

        SimpleDateFormat fmt = new SimpleDateFormat("dd/MM/yy HH:mm", Locale.US);
        for (RecentDocsStore.Entry e : filtered) {
            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setBackground(LiquidGlass.surface(this, 16, true, 0, false));
            card.setPadding(dp(12), dp(12), dp(12), dp(12));
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            clp.bottomMargin = dp(10);
            card.setLayoutParams(clp);

            LinearLayout topRow = new LinearLayout(this);
            topRow.setOrientation(LinearLayout.HORIZONTAL);
            topRow.setGravity(Gravity.CENTER_VERTICAL);

            int iconRes = pickToolIcon(e.toolType);
            int iconColor = pickToolAccent(e.toolType);
            FrameLayout well = LiquidGlass.iconWell(this, iconRes, 38, 19, iconColor, true);
            LinearLayout.LayoutParams wLp = new LinearLayout.LayoutParams(dp(38), dp(38));
            wLp.rightMargin = dp(10);
            well.setLayoutParams(wLp);
            topRow.addView(well);

            LinearLayout infoCol = new LinearLayout(this);
            infoCol.setOrientation(LinearLayout.VERTICAL);
            infoCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

            TextView titleTv = new TextView(this);
            titleTv.setText(e.title);
            titleTv.setTextColor(TEXT_PRIMARY);
            titleTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 13.5f);
            titleTv.setTypeface(Typeface.DEFAULT_BOLD);
            titleTv.setSingleLine(true);
            titleTv.setEllipsize(TextUtils.TruncateAt.MIDDLE);
            infoCol.addView(titleTv);

            String dt = e.timestampMs > 0 ? fmt.format(new Date(e.timestampMs)) : "";
            String subLine = e.toolType + (e.summary.isEmpty() ? "" : (" · " + e.summary))
                    + (dt.isEmpty() ? "" : (" · " + dt));
            TextView subTv = new TextView(this);
            subTv.setText(subLine);
            subTv.setTextColor(TEXT_SECONDARY);
            subTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
            infoCol.addView(subTv);
            topRow.addView(infoCol);

            FrameLayout delBtn = LiquidGlass.vectorIconSquare(
                    this, R.drawable.ic_close, 30, 15, 0xFFFEF2F2, ACCENT_RED, true, v -> {
                        RecentDocsStore.deleteById(this, e.id);
                        reloadAll();
                    });
            delBtn.setLayoutParams(new LinearLayout.LayoutParams(dp(30), dp(30)));
            topRow.addView(delBtn);
            card.addView(topRow);

            if (!e.searchText.isEmpty()) {
                String snip = e.searchText.replace('\n', ' ').trim();
                if (snip.length() > 140) snip = snip.substring(0, 140) + "...";
                TextView snipTv = new TextView(this);
                snipTv.setText(snip);
                snipTv.setTextColor(TEXT_SECONDARY);
                snipTv.setTextSize(TypedValue.COMPLEX_UNIT_DIP, 11.5f);
                snipTv.setBackground(LiquidGlass.solidPill(this, 10, BG_SOFT));
                snipTv.setPadding(dp(10), dp(7), dp(10), dp(7));
                LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                slp.topMargin = dp(8);
                snipTv.setLayoutParams(slp);
                card.addView(snipTv);
            }

            File f = !e.filePath.isEmpty() ? new File(e.filePath) : null;
            boolean hasFile = (f != null && f.exists() && f.isFile());

            LinearLayout actRow = new LinearLayout(this);
            actRow.setOrientation(LinearLayout.HORIZONTAL);
            actRow.setPadding(0, dp(10), 0, 0);

            if (hasFile) {
                LinearLayout shareBtn = LiquidGlass.vectorActionPill(
                        this, R.drawable.ic_share, "แชร์ไฟล์", ACCENT_INDIGO, Color.WHITE, v -> shareFile(f, e.mimeType));
                shareBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(38), 1f));
                actRow.addView(shareBtn);
            }
            if (!e.searchText.isEmpty()) {
                if (actRow.getChildCount() > 0) {
                    View g = new View(this);
                    g.setLayoutParams(new LinearLayout.LayoutParams(dp(8), 1));
                    actRow.addView(g);
                }
                LinearLayout copyBtn = LiquidGlass.vectorActionPill(
                        this, R.drawable.ic_copy, "คัดลอกข้อความ", ACCENT_EMERALD, Color.WHITE, v -> {
                            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                            if (cm != null) {
                                cm.setPrimaryClip(ClipData.newPlainText("OCR Text", e.searchText));
                                Toast.makeText(this, "คัดลอกข้อความแล้ว", Toast.LENGTH_SHORT).show();
                            }
                        });
                copyBtn.setLayoutParams(new LinearLayout.LayoutParams(0, dp(38), 1f));
                actRow.addView(copyBtn);
            }

            if (actRow.getChildCount() > 0) {
                card.addView(actRow);
            }
            listContainer.addView(card);
        }
    }

    private void shareFile(File file, String mime) {
        if (!ProEntitlementManager.requireProForShare(this)) return;
        try {
            File sharedDir = OcrShareProvider.getSharedDir(this);
            File target = file;
            if (!file.getCanonicalPath().startsWith(sharedDir.getCanonicalPath())) {
                target = new File(sharedDir, file.getName());
                if (!target.exists()) {
                    try (java.io.FileInputStream in = new java.io.FileInputStream(file);
                         java.io.FileOutputStream out = new java.io.FileOutputStream(target)) {
                        byte[] buf = new byte[65536];
                        int n;
                        while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                        out.flush();
                    }
                }
            }
            Uri uri = OcrShareProvider.getUriForFile(target);
            Intent i = new Intent(Intent.ACTION_SEND);
            i.setType(mime != null && !mime.isEmpty() ? mime : "application/octet-stream");
            i.putExtra(Intent.EXTRA_STREAM, uri);
            i.setClipData(ClipData.newRawUri(target.getName(), uri));
            i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(Intent.createChooser(i, "แชร์เอกสารผ่าน..."));
        } catch (Exception ex) {
            Toast.makeText(this, "แชร์ไฟล์ไม่สำเร็จ: " + ex.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private static int pickToolIcon(String toolType) {
        if (toolType == null) return R.drawable.ic_lg_file;
        if (toolType.contains("เซ็น")) return R.drawable.ic_lg_sign;
        if (toolType.contains("บัตร")) return R.drawable.ic_lg_idcard;
        if (toolType.contains("รูปภาพ")) return R.drawable.ic_lg_pdf_img;
        if (toolType.contains("Excel")) return R.drawable.ic_lg_excel;
        if (toolType.contains("จัดหน้า")) return R.drawable.ic_lg_organize;
        if (toolType.contains("รวม")) return R.drawable.ic_lg_merge;
        if (toolType.contains("แยก")) return R.drawable.ic_lg_split;
        if (toolType.contains("ย่อ")) return R.drawable.ic_lg_compress;
        if (toolType.contains("DOCX") || toolType.contains("Word")) return R.drawable.ic_docx;
        return R.drawable.ic_lg_ocr;
    }

    private static int pickToolAccent(String toolType) {
        if (toolType == null) return ACCENT_BLUE;
        if (toolType.contains("Excel") || toolType.contains("แยก") || toolType.contains("บัตร")) {
            return ACCENT_EMERALD;
        }
        if (toolType.contains("เซ็น") || toolType.contains("DOCX")) return ACCENT_INDIGO;
        if (toolType.contains("ย่อ")) return ACCENT_AMBER;
        return ACCENT_BLUE;
    }
}
