$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$root = "C:\Users\pmand\Documents\Codex\qtensor-ocr"
$cli = Join-Path $root "build\qtensor_ocr.exe"
$scratch = "C:\Users\pmand\.gemini\antigravity\brain\b7059aa7-2916-46f5-823f-2f3fd55ba50a\scratch"
$uploads = "C:\Users\pmand\.gemini\antigravity\brain\b7059aa7-2916-46f5-823f-2f3fd55ba50a\.user_uploaded"

if (-not (Test-Path $cli)) { throw "Missing CLI: $cli" }

$webDir = Join-Path $scratch "web_test"
$failures = 0

function Assert-Cond($name, $cond, $detail) {
    if ($cond) {
        Write-Host "[PASS] $name ($detail)" -ForegroundColor Green
    } else {
        Write-Host "[FAIL] $name ($detail)" -ForegroundColor Red
        $script:failures++
    }
}

Write-Host "=== 1/15 Text Parity ==="
$vtOut = & $cli --verify-text (Join-Path $root "models\openthai22_text.qocr") (Join-Path $root "models\verify_text_ref.bin") --threads 4 | Out-String
Write-Host $vtOut.Trim()
Assert-Cond "verify-text" ($LASTEXITCODE -eq 0 -and $vtOut -match "det\s+CosSim=1\.000000" -and $vtOut -match "judge9\s+CosSim=1\.000000") "exit=$LASTEXITCODE"

Write-Host "=== 2/15 NLP Parity ==="
$vnOut = & $cli --verify-nlp (Join-Path $root "models\openthai20_nlp_lite.qnlp") (Join-Path $root "models\verify_nlp_ref.bin") | Out-String
Write-Host $vnOut.Trim()
Assert-Cond "verify-nlp" ($LASTEXITCODE -eq 0 -and ([regex]::Matches($vnOut, "\[PASS\]").Count -eq 3)) "exit=$LASTEXITCODE"

function Run-OcrJson($imgPath, $outJson) {
    & $cli --mode text --model (Join-Path $root "models\openthai22_text.qocr") --image $imgPath --threads 4 --json > $outJson
    if ($LASTEXITCODE -ne 0) { throw "OCR failed on $imgPath" }
    return (Get-Content -Raw -Encoding UTF8 $outJson | ConvertFrom-Json)
}

Write-Host "=== 3/15 Bordered 10-Col Table (Receipt.png) ==="
$receiptImg = Join-Path $scratch "Receipt.png"
if (Test-Path $receiptImg) {
    $dRec = Run-OcrJson $receiptImg (Join-Path $scratch "harness_receipt.json")
    $mdRec = $dRec.markdown
    $tCnt = ([regex]::Matches($mdRec, "<table>")).Count
    Assert-Cond "Receipt tables" ($tCnt -eq 3 -and $mdRec -match 'colspan="10"' -and -not ($mdRec -match '\| --- \|')) ("tables=$tCnt ms=$($dRec.total_ms)")
} else {
    Write-Host "[SKIP] Receipt.png not present at $receiptImg"
}

Write-Host "=== 4/15 Vintage Aged Thai Book ==="
$bookImg = Join-Path $uploads "media_1796278474044_68d25515.jpg"
if (Test-Path $bookImg) {
    $dBook = Run-OcrJson $bookImg (Join-Path $scratch "harness_book.json")
    $mdBook = $dBook.markdown
    $falseH2 = ([regex]::Matches($mdBook, "(?m)^## ")).Count
    Assert-Cond "Vintage book layout" ($mdBook -match "(?m)^# คำอุทิศ" -and $falseH2 -eq 0 -and $mdBook -match "พระคุณท่าน ย่อม") ("h2=$falseH2 ms=$($dBook.total_ms)")
} else {
    Write-Host "[SKIP] Vintage book image not present"
}

Write-Host "=== 5/15 Nutrition Facts Camera (3-Col Bordered + 2-Line Cells) ==="
$nutriImg = Join-Path $uploads "media_1796280002047_bf7e58b7.jpg"
if (Test-Path $nutriImg) {
    $dNutri = Run-OcrJson $nutriImg (Join-Path $scratch "harness_nutri.json")
    $mdNutri = $dNutri.markdown
    $nTables = ([regex]::Matches($mdNutri, "<table>")).Count
    $sugarsRow = ($mdNutri -match "<tr><td>Sugar[^<]*น้ำตาล[^<]*</td><td>1\.32</td><td>0\.21</td></tr>")
    $sodiumRow = ($mdNutri -match "<tr><td>Sodiu[^<]*โซเดียม[^<]*</td><td>1184</td><td>189</td></tr>")
    Assert-Cond "Nutrition 2-line coalescing" ($nTables -eq 1 -and $sugarsRow -and $sodiumRow) ("tables=$nTables sugarsRow=$sugarsRow sodiumRow=$sodiumRow ms=$($dNutri.total_ms)")
} else {
    Write-Host "[SKIP] Nutrition image not present"
}

Write-Host "=== 6/15 Handwritten Study Note (Tahomo) ==="
$tahomoImg = Join-Path $uploads "media_1796286793290_6d9deb82.jpg"
if (Test-Path $tahomoImg) {
    $dTah = Run-OcrJson $tahomoImg (Join-Path $scratch "harness_tahomo.json")
    $mdTah = $dTah.markdown
    $idxAll = $mdTah.IndexOf("ครบทุกแบบ")
    $idxHot = $mdTah.IndexOf("ร้อน, อุ่น, หนาว")
    $hasUrl = $mdTah.Contains("www.facebook.com/craftyfont")
    Assert-Cond "Tahomo order & URL" ($idxAll -ge 0 -and $idxHot -gt $idxAll -and $hasUrl) ("idxAll=$idxAll idxHot=$idxHot hasUrl=$hasUrl ms=$($dTah.total_ms)")
} else {
    Write-Host "[SKIP] Tahomo image not present"
}

Write-Host "=== 7/15 Official Thai Announcement (Wikimedia) ==="
$docImg = Join-Path $webDir "thai_doc.png"
if (Test-Path $docImg) {
    $dDoc = Run-OcrJson $docImg (Join-Path $scratch "harness_thaidoc.json")
    $mdDoc = $dDoc.markdown
    Assert-Cond "Thai announcement" ($mdDoc.Contains("ประกาศ") -and -not $mdDoc.Contains("ปร่ะกาศ") -and $mdDoc.Contains("๒๕๕๙")) ("ms=$($dDoc.total_ms)")
} else {
    Write-Host "[SKIP] thai_doc.png not present"
}

Write-Host "=== 8/15 Library Price List Multi-Block (Wikimedia) ==="
$menuImg = Join-Path $webDir "thai_menu2.jpg"
if (Test-Path $menuImg) {
    $dMenu = Run-OcrJson $menuImg (Join-Path $scratch "harness_menu2.json")
    $mdMenu = $dMenu.markdown
    $idxLib = $mdMenu.IndexOf("The Benbrook Library")
    $idxAssoc = $mdMenu.IndexOf("associated with each item")
    Assert-Cond "Price List order & table" ($idxLib -ge 0 -and $idxAssoc -gt $idxLib -and $mdMenu.Contains("<table>") -and $mdMenu.Contains("Black and White Copies")) ("idxLib=$idxLib idxAssoc=$idxAssoc ms=$($dMenu.total_ms)")
} else {
    Write-Host "[SKIP] thai_menu2.jpg not present"
}

Write-Host "=== 9/15 Exam Book p.95 (Shaded 3-Col Tables) ==="
$ex95 = Join-Path $uploads "media_1796288705651_aecc1d26.jpg"
if (Test-Path $ex95) {
    $d95 = Run-OcrJson $ex95 (Join-Path $scratch "harness_ex95.json")
    $md95 = $d95.markdown
    $hasPhantomSpan = ($md95 -match 'colspan="(?:1[0-9]|[2-9][0-9])"')
    Assert-Cond "Exam p.95 no phantom colspan" ($md95.Contains("<table>") -and -not $hasPhantomSpan -and $md95.Contains("ตัวเลือก ก")) ("phantom=$hasPhantomSpan ms=$($d95.total_ms)")
} else {
    Write-Host "[SKIP] Exam p.95 not present"
}

Write-Host "=== 10/15 Exam Book p.89 (Borderless Idiom 2-Col Table) ==="
$ex89 = Join-Path $uploads "media_1796288705657_6a1be866.jpg"
if (Test-Path $ex89) {
    $d89 = Run-OcrJson $ex89 (Join-Path $scratch "harness_ex89.json")
    $md89 = $d89.markdown
    Assert-Cond "Exam p.89 2-col table" ($md89.Contains("<table>") -and $md89.Contains("เส้นผมบังภูเขา") -and $md89.Contains("หมูในอวย")) ("ms=$($d89.total_ms)")
} else {
    Write-Host "[SKIP] Exam p.89 not present"
}

Write-Host "=== 11/15 Exam Book p.87 (Gutter Split & 2-Line Idiom Merge) ==="
$ex87 = Join-Path $uploads "media_1796288705661_f5694938.jpg"
if (Test-Path $ex87) {
    $d87 = Run-OcrJson $ex87 (Join-Path $scratch "harness_ex87.json")
    $md87 = $d87.markdown
    $mergedIdiom = ($md87 -match "ปลูกเรือนตามใจผู้อยู่ ผูกอู่ตามใจผู้นอน")
    $pakInTbl = ($md87 -match "<td>ปากปราศรัยน้ำใจเชือดคอ</td>")
    Assert-Cond "Exam p.87 gutter & 2-line wrap" ($md87.Contains("<table>") -and $mergedIdiom -and $pakInTbl) ("mergedIdiom=$mergedIdiom pakInTbl=$pakInTbl ms=$($d87.total_ms)")
} else {
    Write-Host "[SKIP] Exam p.87 not present"
}

Write-Host "=== 12/15 Math Exam p.45 (Multi-Level Indentation Preservation) ==="
$ex45 = Join-Path $uploads "media_1796289240698_8cd14893.jpg"
if (Test-Path $ex45) {
    $d45 = Run-OcrJson $ex45 (Join-Path $scratch "harness_ex45.json")
    $md45 = $d45.markdown
    $idx43 = $md45.IndexOf("43")
    $idx44 = $md45.IndexOf("44")
    $bboxMatches = [regex]::Matches($md45, "<!-- BBOX:([0-9.]+),([0-9.]+),([0-9.]+),([0-9.]+),[^>]+-->")
    $leftBlocks = 0
    $indentedBlocks = 0
    foreach ($bm in $bboxMatches) {
        $bx1 = [double]$bm.Groups[1].Value
        if ($bx1 -lt 0.16) { $leftBlocks++ }
        if ($bx1 -ge 0.24 -and $bx1 -le 0.55) { $indentedBlocks++ }
    }
    Assert-Cond "Math p.45 indentation tiers" ($idx43 -ge 0 -and $idx44 -gt $idx43 -and $leftBlocks -ge 1 -and $indentedBlocks -ge 2) ("idx43=$idx43 idx44=$idx44 left=$leftBlocks indented=$indentedBlocks ms=$($d45.total_ms)")
} else {
    Write-Host "[SKIP] Exam p.45 not present"
}

Write-Host "=== 13/15 Math Exam p.47 (Row-Pairing Order, TabRow, Inequality Context) ==="
$ex47 = Join-Path $uploads "media_1796290220971_5284d1ca.jpg"
if (Test-Path $ex47) {
    $d47 = Run-OcrJson $ex47 (Join-Path $scratch "harness_ex47.json")
    $md47 = $d47.markdown
    $i47 = $md47.IndexOf("ข้อ 47")
    $iP2 = $md47.IndexOf("พิจารณาข้อสรุปที่ 2")
    $iAns1 = $md47.IndexOf("ตอบข้อ ง เนื่องจาก")
    $i48 = $md47.IndexOf("ข้อ 48")
    $iAns2 = $md47.IndexOf("ตอบข้อ ข เนื่องจาก")
    $noTbl = -not $md47.Contains("<table>")
    $hasTab = $md47.Contains("TABSEG:")
    Write-Host $md47
    Assert-Cond "Math p.47 order & no fake table" ($i47 -ge 0 -and $iP2 -gt $i47 -and $iAns1 -gt $iP2 -and $i48 -gt $iAns1 -and $iAns2 -gt $i48 -and $noTbl -and $hasTab) ("i47=$i47 iP2=$iP2 iAns1=$iAns1 i48=$i48 iAns2=$iAns2 noTbl=$noTbl hasTab=$hasTab ms=$($d47.total_ms)")
} else {
    Write-Host "[SKIP] Exam p.47 not present"
}

Write-Host "=== 14/15 Math Exam p.53 (2D Stacked Fraction Vinculum + No Fake Table) ==="
$ex53 = Join-Path $uploads "media_1796290220972_c6220bd7.jpg"
if (Test-Path $ex53) {
    $d53 = Run-OcrJson $ex53 (Join-Path $scratch "harness_ex53.json")
    $md53 = $d53.markdown
    $i57 = $md53.IndexOf("ข้อ 57")
    $i58 = $md53.IndexOf("ข้อ 58")
    $fracCnt = ([regex]::Matches($md53, "<frac>")).Count
    $noTbl53 = -not $md53.Contains("<table>")
    Write-Host $md53
    Assert-Cond "Math p.53 fractions & no fake table" ($i57 -ge 0 -and $i58 -gt $i57 -and $fracCnt -ge 2 -and $noTbl53) ("i57=$i57 i58=$i58 frac=$fracCnt noTbl=$noTbl53 ms=$($d53.total_ms)")
} else {
    Write-Host "[SKIP] Exam p.53 not present"
}

Write-Host "=== 15/15 English Exam p.161 (Deskew Line Order + Callout Boxes + Blanks) ==="
$ex161 = Join-Path $uploads "media_1796290220975_54dc81a9.jpg"
if (Test-Path $ex161) {
    $d161 = Run-OcrJson $ex161 (Join-Path $scratch "harness_ex161.json")
    $md161 = $d161.markdown
    $iHealth = $md161.IndexOf("health insurance")
    $iNextYr = $md161.IndexOf("for that next year")
    $calloutCnt = ([regex]::Matches($md161, ",Callout -->")).Count
    $blankCnt = ([regex]::Matches($md161, "______")).Count
    Write-Host $md161
    Assert-Cond "English p.161 deskew, callouts & blanks" ($iHealth -ge 0 -and $iNextYr -gt $iHealth -and $calloutCnt -ge 3 -and $blankCnt -ge 2) ("iHealth=$iHealth iNextYr=$iNextYr callouts=$calloutCnt blanks=$blankCnt ms=$($d161.total_ms)")
} else {
    Write-Host "[SKIP] Exam p.161 not present"
}

if ($failures -gt 0) {
    Write-Host "HARNESS FAILED ($failures failures)" -ForegroundColor Red
    exit 1
}
Write-Host "ALL HARNESS CHECKS PASSED!" -ForegroundColor Green
