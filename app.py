import io
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# アプリのタイトル
st.title("📊 高速フーリエ変換 (FFT) & 周波数成分解析")

# 1. ファイルアップローダー（テキストファイル、TXT/CSVなどに対応）
uploaded_file = st.file_uploader(
    "解析するテキストファイル (.txt, .csv など) をアップロードしてください",
    type=["txt", "csv", "dat"],
)

if uploaded_file is not None:
    try:
        # アップロードされたファイルを numpy.loadtxt で読み込み
        data = np.loadtxt(uploaded_file)
        x = data[:, 0]
        y = data[:, 1]

        # 解析準備
        N = len(y)
        dt = x[1] - x[0]
        fft_raw = np.fft.fft(y)
        freq = np.fft.fftfreq(N, d=dt)

        # スペクトル計算
        half = N // 2
        freq_pos = freq[:half]
        amp_pos = np.abs(fft_raw[:half]) * 2.0 / N
        amp_pos[0] = np.abs(fft_raw[0]) / N
        phase_pos = np.angle(fft_raw[:half])

        # 本数の指定
        num_comp = 20

        # 0Hz以外で振幅が大きい順にインデックスを取得
        search_range = amp_pos[1:]
        actual_num = min(num_comp, len(search_range))
        indices = np.argsort(search_range)[-actual_num:] + 1
        indices = np.sort(indices)  # 周波数順に並べ替え

        # グラフの準備（元のレイアウトを完全維持）
        fig = plt.figure(figsize=(12, 10))

        # 上段：元データプロット
        ax1 = plt.subplot(2, 1, 1)
        ax1.plot(x, y, "o", label="Original", markersize=3, alpha=0.3)

        y_sum = np.zeros_like(x) + amp_pos[0]
        colors = plt.cm.tab20(np.linspace(0, 1, actual_num))

        # 下段：各成分のプロットと合成波の計算
        ax2 = plt.subplot(2, 1, 2)
        for i, idx in enumerate(indices):
            f = freq_pos[idx]
            A = amp_pos[idx]
            P = phase_pos[idx]

            y_each = A * np.cos(2 * np.pi * f * x + P)
            y_sum += y_each

            ax2.plot(
                x,
                y_each,
                label=f"{f:.1f}Hz",
                color=colors[i],
                alpha=0.6,
                linewidth=1,
            )

        # 上段に合成波をプロット
        ax1.plot(
            x,
            y_sum,
            "--",
            color="red",
            label=f"Sum of {actual_num} comps",
            linewidth=1.5,
        )
        ax1.set_title(f"Reconstruction with Top {actual_num} Components")
        ax1.legend(loc="upper right", fontsize="small")
        ax1.grid(True)

        # 下段のレイアウト調整
        ax2.set_title(f"Individual Top {actual_num} Components")
        ax2.set_xlabel("X")
        ax2.set_ylabel("Amplitude")
        ax2.grid(True)

        # 20本あるため、凡例を4列にして小さく表示
        ax2.legend(
            loc="upper right", fontsize="xx-small", ncol=4, framealpha=0.5
        )

        plt.tight_layout()

        # 2. 画面にグラフを表示
        st.pyplot(fig)

        # 3. グラフ画像をダウンロードするためのメモリバッファを作成
        img_buffer = io.BytesIO()
        fig.savefig(img_buffer, format="png", dpi=300, bbox_inches="tight")
        img_buffer.seek(0)

        # 画像ダウンロードボタンの配置
        st.download_button(
            label="🖼️ グラフ画像をダウンロード (PNG)",
            data=img_buffer,
            file_name="fft_analysis_result.png",
            mime="image/png",
        )

    except Exception as e:
        st.error(f"ファイルの読み込みまたは処理中にエラーが発生しました: {e}")
else:
    st.info("上のエリアにテキストファイルをドロップ（または選択）してください。")