# 影像處理作業三｜影像復原

## 一、技術說明｜作業目的與執行流程

### 1.1 作業目的與環境

以四組 512 × 512 灰階 BMP 驗證兩種頻域復原方法。直接反濾波搭配低通濾波，以限制高頻雜訊放大。最小均方誤差維納濾波則考慮加性雜訊。每組含原圖與退化圖，所有影像維持 0 至 255 灰階顯示。依題目，高斯雜訊平均值為 0，標準差為 10，空間域變異數為 100 灰階級平方。

程式使用 Windows、Python 3.12、uv。NumPy 提供浮點、複數與陣列運算，Pillow 解碼 BMP、輸出 PNG 及排版，Matplotlib 繪製頻率圖，Tkinter 提供介面。pytest 驗證演算法與整合流程，PyInstaller 建置獨立執行檔，ReportLab 將本 Markdown 和經驗證的實驗資料排成 PDF。

### 1.2 程式架構與執行

1. 將課程附檔的八張 BMP 放入 `HW3_test_image/`。pipeline 核對 BMP 格式、原生 8-bit 灰階、512 × 512 及 SHA-256。依共同編號配對後，以 16 × 16 區塊平均驗證內容。每張原圖與同號退化圖的相關最高（0.992 至 0.998）。

2. 使用 `scripts/estimate_degradation.py` 擬合系統參數，使用 `scripts/compare_parameters.py` 比較低通及 Wiener 參數。共用值與各圖覆寫記在 `configs/selected.json`。

3. 執行 `python -m image_restoration`。algorithms 以每組退化圖的頻譜與給定的退化響應計算兩法。原圖與退化檔逐位元組複製，復原輸出為 512 × 512 PNG。批次保存對照圖、頻率圖、CSV 與 JSON 清單。

4. 執行 `run_homework.py` 或雙擊 `ImageRestoration.exe`。下拉選單、前後按鈕或左右鍵可切換組別。雙擊圖像可檢視原始解析度。修改低通種類、截止頻率、階數或 Wiener K 後，按 Regenerate preview 在背景計算當前組別的預覽。預覽保存在記憶體。

5. 報告與封裝工具檢查來源、設定及輸出的指紋。執行檔可用 `--cli` 批次重跑。只有退化圖時，可加 `--degraded` 與 `--pair` 讀取選定設定並輸出復原影像。

<!-- page -->
## 一、技術說明｜退化模型與手動 FFT

### 1.3 影像退化模型

對線性、空間不變系統，頻域表示為 `G(u,v) = H(u,v) F(u,v) + N(u,v)`。F 為原圖頻譜，G 為退化圖頻譜，N 為加性雜訊頻譜。作業題目給出大氣擾動退化函數，系統參數 k 由資料估計。

`H(u,v) = exp[-k (u² + v²)^(5/6)]`

Chapter 5 第 52、57 頁使用相同冪次。第 57 頁圖例把直流移至中央，式中的 M/2、N/2 為中心偏移。程式以未移位的有號頻點運算。每軸 512 點的索引依序對應 `0, 1, …, 255, -256, …, -1`。水平 u 為欄，垂直 v 為列。對此方形影像與徑向模型，兩軸的命名互換不影響結果。k 的單位為 bins^(-5/3)。若將座標改為 cycles/pixel，係數需乘上 512^(5/3)。頻譜移位只用於顯示。

### 1.4 Radix-2 FFT 與 IFFT

前向定義為 `X[k] = Σ x[n] exp(-j 2πkn/N)`，逆向指數符號相反，每軸除以 N。二維先逐列再逐欄，逆向總正規化為 1/(512 × 512)。先按位元反轉重排索引，再將蝶形分組長度由 2 逐次加倍。每階以 cos、sin 算出旋轉因子 W，將同一組偶項 E 與奇項 O 結合成 E + W·O 與 E - W·O。

```
result = contiguous(values[..., reversed_indices])
for twiddles in plan:
    groups = reshape_into_butterfly_blocks(result)
    even = copy_first_half(groups)
    odd = second_half(groups) * twiddles
    set_halves(groups, even + odd, even - odd)
```

灰階使用 float64，頻譜使用 complex128。原生 512 × 512 網格直接按 DFT 的週期邊界描述循環捲積。逆轉換確認虛部僅為數值誤差，實部限幅至 [0,255]，最後以 `floor(value + 0.5)` 取整。這是復原輸出規則。退化檔量化規則另由資料比較。

<!-- page -->
## 一、技術說明｜兩種復原方法

### 1.5 直接反濾波與低通濾波

`F_hat = G/H = F + N/H`。|H| 很小時，N/H 大幅放大雜訊。令 P 為低通響應，則 `F_hat = (P/H) G`。Chapter 5 第 57 頁示範 10 階 Butterworth 作為低通限制。本題要求搭配低通，實驗一併比較其他低通種類和階數。

| 低通 | 以 D = sqrt(u² + v²) 計算的振幅響應 |
| --- | --- |
| Ideal | D ≤ D0 時為 1，其餘為 0 |
| Butterworth | 1 / [1 + (D / D0)^(2n)] |
| Gaussian | exp[-0.5 (D / D0)²] |

程式對 `P = 0` 或 `|H| < 10^(-8)` 的頻率設零，直接跳過除法。對有平滑尾端的低通濾波器，仍須檢查 P/H 的完整響應。

### 1.6 最小均方誤差維納濾波

Chapter 5 第 59 至 61 頁指出，在雜訊與訊號不相關等條件下，Wiener 濾波最小化期望平方誤差。公式為 `F_hat = H* G / (|H|² + Sn/Sf)`。複數共軛乘回可抵銷相位。在雜訊比趨近零且 H 可逆時，`H*/|H|² = 1/H`。

未知的功率譜比可用常數 K 近似，得到 `F_hat = H* G / (|H|² + K)`。K 是無因次的雜訊與訊號功率比。若假設 IID 雜訊，未正規化 DFT 中每個頻點的期望雜訊功率為 MN × 100，仍需 Sf 才能形成比值。此作業使用常數 K，由退化圖直接計算結果。分母低於 `10^(-16)` 時將響應設零。

```
np.divide(low_pass, h, out=inverse, where=(low_pass > 0) & (abs_h >= eps))
denominator = abs_h ** 2 + K
np.divide(h.conj(), denominator, out=wiener, where=denominator >= eps ** 2)
```

<!-- page -->
## 二、實驗結果｜退化參數 k 的估計

### 2.1 概似目標與量化

以原圖 f 計算參數 k 的無雜訊預測 `μ_k = IFFT2(H_k FFT2(f))`。假設加性雜訊獨立且服從 N(0, 10²)。每個整數灰階 y 的機率為預測灰階加上高斯雜訊落在該量化區間的機率。將所有像素機率取負對數相加，作為最小化目標。

四捨五入模型的內部區間為 [y-0.5, y+0.5)，端點 0 與 255 的區間延伸到負、正無窮，分界為 0.5 與 254.5。向下取整模型對應 [y, y+1)，端點分界是 1 與 255。內部機率以三點 Gauss-Legendre 求積計算，端點使用常態分布累積機率。截幅像素亦計入目標。

先在 k = 10^(-7) 至 0.05 作 17 點對數等距搜尋，再以最佳點兩側作括界，在 log(k) 上用黃金分割細化到區間寬度低於 10^(-8)。共用 k 的目標為四組負對數概似總和。個別擬合則逐組分開求最小值。兩種量化假設均重複此程序。

{{fit}}

預測 MSE 比較退化圖與無雜訊預測經量化所得的影像。殘差統計使用預測灰階 35 至 220 的樣本。第二組端點像素比例較高，截幅會壓縮觀察到的殘差。共用擬合值接近講義例題的 0.0025，本作業以資料估計值執行後續復原。

<!-- page -->
## 二、實驗結果｜復原參數選擇

### 2.2 參數搜尋

固定前頁估得的 k，每組測試 25 個介於 10 至 330 bins 的截止值，搭配 Ideal、Gaussian 及 Butterworth n = 2、4、8、10、16，共 175 個反濾波組合。Wiener K 比較介於 0.0001 至 1.0 的 27 個值。每項方法按 8-bit 復原結果對原圖的最低 MSE 選定設定。試驗 CSV 和固定灰階的比較圖可逐候選查核。

{{selection}}

各低通種類在候選最佳設定下的 PSNR（dB）如下。

{{families}}

預測雜訊標準差使用 `10 sqrt(mean(|T(u,v)|²))`，其中 T 為有效濾波響應。此數值描述全圖的 IID 白雜訊經線性濾波後、限幅與取整前的增益。

### 2.3 評量指標與四組總表

`MSE = Σ(f_hat - f)² / (MN)`，`PSNR = 10 log10(255² / MSE)`。MSE 為 0 時 PSNR 為無窮大。指標用存檔的 8-bit 灰階計算。

{{metrics}}

原圖用於估計 k、選擇濾波參數、評量及顯示。復原只以退化圖、模型及設定運算。各組使用同組參考圖調參，因此此處評量描述現有四組的重現結果。其它影像的表現有待獨立評估。

<!-- page -->
## 二、實驗結果｜3-1.bmp

{{image:3-1.bmp}}

<!-- page -->
## 二、實驗結果｜3-2.bmp

{{image:3-2.bmp}}

<!-- page -->
## 二、實驗結果｜3-3.bmp

{{image:3-3.bmp}}

<!-- page -->
## 二、實驗結果｜3-4.bmp

{{image:3-4.bmp}}

<!-- page -->
## 三、討論與結論

{{discussion}}

直接反濾波使用徑向低通限制頻帶。截止值太小會犧牲可復原的邊緣和細紋。截止值太大時，H 快速衰減，P/H 可能放大雜訊。Ideal 的截止點突變，對應空間響應的旁瓣，容易在輪廓附近產生振鈴。低階 Butterworth 與 Gaussian 轉折較柔，本模型仍須留意衰減較緩的尾端。各圖在搜尋網格的最低 MSE 都出現在八階 Butterworth，截止值落在 55 至 60 bins。

Wiener 響應由 H 與 K 共同決定。對本題正實數 H，其峰值為 `1/(2 sqrt(K))`，在 `|H| = sqrt(K)` 時取得。K 變小時峰值提高，噪聲與部分細節一起增強。K 增大會抑制更多頻率，並降低直流增益。常數 K 無法反映每個頻率的實際訊號功率。截幅也會改變加性白雜訊模型。即使部分輪廓變清楚，H 過小處的細節仍難恢復。全圖 PSNR 無法描述局部暈圈與細紋，因此以等尺度影像輔助比較。

以 3-2 為例，八階 Butterworth 的截止取 25、55、75 bins 時，PSNR 依序為 20.93、24.47、19.21 dB，預測雜訊標準差為 1.10、6.63、32.25 灰階。維納 K 取 0.001、0.02、0.3 時，PSNR 依序為 18.69、24.22、17.66 dB，預測雜訊標準差為 34.85、7.27、1.51 灰階。兩法皆顯示過度保守或過度放大的代價。

對照圖中，3-1 的建築輪廓及 3-3 的街廓在復原後較清楚，狹窄窗格、小物及細紋仍比原圖模糊。3-2 的花瓣尖端輪廓較易辨認，但背景可見殘留顆粒。這些差異與低通抑制細節及反濾波增加部分頻帶增益一致。

### 3.1 可重現驗證與 AI 輔助

手動 FFT 與 IFFT 使用獨立直接 DFT、逆轉換及已知合成退化案例驗證。官方影像和圖表以 SHA-256 核對。重跑可比較影像雜湊與指標，計時隨環境變動。頻率圖的對數僅用於顯示頻譜振幅。

本專案使用 OpenAI Codex 協助改寫 HW2 基礎設施、實作演算法與測試、估計退化系統、執行參數實驗、分析結果及撰寫報告。腳本依預先設定的 MSE 準則選擇參數。題目禁止抄襲，所提供的題目資訊未明示 AI 授權。繳交前應核對課程的其他學術誠信及 AI 使用規定。

<!-- page -->
## 四、參考文獻與附錄

1. 柳金章，影像處理作業三 Image Restoration，國立中正大學 eCourse2。公式依學生提供的題目內容。測試圖取自課程附檔 HW3_test_image.zip。
https://ecourse2.ccu.edu.tw/mod/assign/view.php?id=1435268

2. 柳金章，影像處理課程講義 Chapter 0 第 11 頁及 Chapter 5 第 2 至 4、52、57、59 至 62 頁。
https://ecourse2.ccu.edu.tw/mod/resource/view.php?id=1435255

3. R. C. Gonzalez and R. E. Woods, Digital Image Processing, 4th ed., Pearson, 2018, Ch. 4-5.
4. J. W. Cooley and J. W. Tukey, An algorithm for the machine calculation of complex Fourier series, Mathematics of Computation 19, 297-301, 1965. DOI 10.1090/S0025-5718-1965-0178586-1.

5. 前次作業 Image Processing Image Sharpening，commit `265c1edbc0e0fe94e5c31bd91cdb5032888165f3`。沿用手動 FFT 核心、uv、Tkinter 操作與背景預覽、圖表、ReportLab 版型、PyInstaller 規格及 ZIP 驗證工作流程。
https://github.com/whoami13579/Image_Processing_Image_Sharpening/tree/265c1edbc0e0fe94e5c31bd91cdb5032888165f3

6. 本次作業原始碼倉庫。
https://github.com/whoami13579/Image_Processing_Image_Restoration

### 附錄｜重現入口

於專案根目錄開啟 PowerShell。封面資料由本機 `report/student.json` 讀取。

```
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
uv run --locked python scripts/estimate_degradation.py
uv run --locked python scripts/compare_parameters.py
uv run --locked python -m image_restoration --input HW3_test_image --output outputs
uv run --locked python run_homework.py
uv run --locked python report/build_report.py
uv run --locked python -m PyInstaller --noconfirm --clean ImageRestoration.spec
uv run --locked python scripts/build_submission.py
```
