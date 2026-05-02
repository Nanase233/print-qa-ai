import streamlit as st
import requests
import base64
from PIL import Image

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="PrintQA — 3D打印智能质检",
    page_icon="🔍",
    layout="wide"
)

st.title("PrintQA · 3D打印智能质检系统")
st.caption("多模态缺陷诊断 · 知识库驱动 · 实时参数建议")

col_input, col_report, col_ref = st.columns([1.2, 2, 1])

with col_input:
    st.subheader("📤 输入")
    uploaded_file = st.file_uploader(
        "上传缺陷图片",
        type=["jpg", "jpeg", "png"],
        help="建议上传清晰、光线充足的图片，分辨率至少300×300"
    )
    printer_model = st.selectbox("打印机型号", [
        "Bambu Lab X1C", "Bambu Lab P1S", "Creality Ender-3 V2",
        "Prusa i3 MK4", "Creality K1", "其他FDM机型"
    ])
    material = st.selectbox("打印材料", ["PLA", "PETG", "ABS", "TPU", "ASA"])
    diagnose_btn = st.button("🔍 开始诊断", type="primary", use_container_width=True)
    if uploaded_file:
        st.image(Image.open(uploaded_file), caption="上传的图片", use_column_width=True)

with col_report:
    st.subheader("📋 诊断报告")

    if diagnose_btn and uploaded_file:
        with st.spinner("AI正在分析，请稍候（约15秒）..."):
            img_b64 = base64.b64encode(uploaded_file.read()).decode("utf-8")
            try:
                r = requests.post(f"{API_BASE}/diagnose", json={
                    "image_base64": img_b64,
                    "printer_model": printer_model,
                    "material": material
                }, timeout=90)
                r.raise_for_status()
                st.session_state["report"] = r.json()
                st.session_state["feedback_sent"] = False
            except requests.exceptions.HTTPError:
                st.error(f"诊断失败：{r.json().get('detail', '未知错误')}")
            except Exception as e:
                st.error(f"网络错误：{e}")

    if "report" in st.session_state:
        report = st.session_state["report"]
        conf = report["confidence"]
        conf_icon = "🟢" if conf >= 0.7 else "🟡" if conf >= 0.5 else "🔴"

        st.markdown(f"### {conf_icon} {report['defect_type']}")
        st.progress(conf, text=f"置信度：{conf*100:.0f}%")

        if report.get("uncertainty_note"):
            st.warning(f"⚠️ {report['uncertainty_note']}")

        st.markdown("**根本原因**")
        for cause in report["root_causes"]:
            st.markdown(f"- {cause}")

        st.markdown("**参数调整建议**")
        for p in report["param_suggestions"]:
            st.markdown(
                f"- **{p['param']}**：`{p['from_value']}` → `{p['to_value']}`  \n"
                f"  _{p['description']}_"
            )

        with st.expander("🔎 查看AI视觉分析原文（可溯源）"):
            st.text(report["vision_description"])

        st.divider()
        st.markdown("**这个建议解决了你的问题吗？**")

        def send_feedback(result):
            requests.post(f"{API_BASE}/feedback", json={
                "diagnosis_id": report["diagnosis_id"],
                "result": result
            })
            st.session_state["feedback_sent"] = True

        if not st.session_state.get("feedback_sent"):
            fb1, fb2, fb3 = st.columns(3)
            with fb1:
                if st.button("✅ 解决了", use_container_width=True):
                    send_feedback("solved"); st.rerun()
            with fb2:
                if st.button("⚠️ 部分解决", use_container_width=True):
                    send_feedback("partial"); st.rerun()
            with fb3:
                if st.button("❌ 未解决", use_container_width=True):
                    send_feedback("unsolved"); st.rerun()
        else:
            st.success("感谢反馈！数据已记录用于改进诊断准确率")

with col_ref:
    st.subheader("📚 参考案例")
    if "report" in st.session_state:
        for case_id in st.session_state["report"].get("reference_cases", []):
            with st.container(border=True):
                st.caption(f"案例 #{case_id}")
                try:
                    st.image(f"data/images/{case_id}.jpg", use_column_width=True)
                except:
                    st.caption("（暂无参考图）")
    else:
        st.caption("诊断完成后显示相似案例")

st.divider()
try:
    stats = requests.get(f"{API_BASE}/stats", timeout=3).json()
    m1, m2, m3 = st.columns(3)
    m1.metric("累计诊断次数", stats["total_diagnoses"])
    m2.metric("反馈记录数", stats["total_feedbacks"])
    m3.metric("问题解决率", f"{stats['solve_rate']*100:.0f}%")
except:
    pass
