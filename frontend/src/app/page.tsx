"use client";

import { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

interface ThoughtEvent { message: string; details?: string[]; }
interface ToolEvent { message: string; }
interface ResultEvent { report: string; }

interface TimelineEntry {
  type: "thought" | "tool" | "error" | "done";
  text: string;
  timestamp: string;
}

const EXAMPLES = [
  "分析宁德时代2025H1财报及固态电池布局",
  "Compare Tesla and BYD revenue growth in 2025",
  "深度研究英伟达在AI芯片市场的竞争格局",
  "Analyze Apple's services revenue trajectory",
];

export default function HomePage() {
  const [query, setQuery] = useState("");
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [timeline, setTimeline] = useState<TimelineEntry[]>([]);
  const [report, setReport] = useState<string | null>(null);
  const [phase, setPhase] = useState<"idle" | "streaming" | "done">("idle");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [timeline]);

  const ts = () => new Date().toLocaleTimeString("zh-CN", { hour12: false });

  const startResearch = async () => {
    if (!query.trim() || isAnalyzing) return;
    setIsAnalyzing(true);
    setTimeline([]);
    setReport(null);
    setPhase("streaming");

    try {
      const res = await fetch("/api/v1/research/task", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: query.trim(), depth: "deep" }),
      });
      const data = await res.json();
      const taskId = data.task_id;
      setTimeline(prev => [...prev, { type: "thought", text: `任务已提交 — ID: ${taskId}`, timestamp: ts() }]);

      const evtSource = new EventSource(`/api/v1/research/stream/${taskId}`);

      evtSource.addEventListener("thought", (e) => {
        try {
          const p: ThoughtEvent = JSON.parse(e.data);
          setTimeline(prev => [...prev, { type: "thought", text: p.message, timestamp: ts() }]);
          if (p.details) {
            p.details.forEach((d, i) => {
              setTimeout(() => {
                setTimeline(prev => [...prev, { type: "tool", text: `子问题 ${i + 1}: ${d}`, timestamp: ts() }]);
              }, (i + 1) * 250);
            });
          }
        } catch {/* */}
      });

      evtSource.addEventListener("tool", (e) => {
        try {
          const p: ToolEvent = JSON.parse(e.data);
          setTimeline(prev => [...prev, { type: "tool", text: p.message, timestamp: ts() }]);
        } catch {/* */}
      });

      evtSource.addEventListener("result", (e) => {
        try {
          const p: ResultEvent = JSON.parse(e.data);
          setReport(p.report);
          setTimeline(prev => [...prev, { type: "done", text: "报告生成完毕", timestamp: ts() }]);
        } catch {/* */}
      });

      evtSource.addEventListener("error", (e) => {
        if (e instanceof MessageEvent && e.data) {
          try {
            const p = JSON.parse(e.data);
            setTimeline(prev => [...prev, { type: "error", text: `错误: ${p.error}`, timestamp: ts() }]);
          } catch {/* */}
        }
      });

      evtSource.addEventListener("done", (e) => {
        try {
          const p = JSON.parse((e as MessageEvent).data);
          if (p.status === "completed") setPhase("done");
        } catch {/* */}
        evtSource.close();
        setIsAnalyzing(false);
      });

      evtSource.onerror = () => {
        evtSource.close();
        setIsAnalyzing(false);
        setTimeline(prev => [...prev, { type: "error", text: "连接已断开", timestamp: ts() }]);
      };
    } catch (err) {
      setTimeline(prev => [...prev, { type: "error", text: `提交失败: ${err}`, timestamp: ts() }]);
      setIsAnalyzing(false);
    }
  };

  const dotColor = (type: string) =>
    type === "thought" ? "var(--accent-warm)" :
    type === "tool" ? "var(--accent-blue)" :
    type === "error" ? "var(--accent-red)" : "var(--accent-green)";

  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
      {/* Header */}
      <header style={{
        display: "flex", alignItems: "center", justifyContent: "space-between",
        padding: "16px 32px",
        borderBottom: "1px solid var(--border-light)",
        background: "var(--bg-card)",
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{
            width: 32, height: 32, borderRadius: 8,
            background: "linear-gradient(135deg, var(--accent-primary), var(--accent-warm))",
            display: "flex", alignItems: "center", justifyContent: "center",
            color: "#fff", fontWeight: 700, fontSize: 14,
          }}>F</div>
          <span style={{
            fontFamily: "var(--font-body)", fontWeight: 700, fontSize: 16,
            color: "var(--text-primary)", letterSpacing: "-0.02em",
          }}>FinDeepResearch</span>
        </div>
        <div style={{
          display: "flex", alignItems: "center", gap: 6,
          fontSize: 12, color: "var(--text-tertiary)",
        }}>
          <span style={{ width: 6, height: 6, borderRadius: "50%", background: "var(--accent-green)", display: "inline-block" }} />
          在线
        </div>
      </header>

      {/* Main */}
      <main style={{ flex: 1, maxWidth: 720, width: "100%", margin: "0 auto", padding: "48px 24px 80px" }}>

        {/* Hero */}
        <AnimatePresence>
          {phase === "idle" && (
            <motion.div
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -12 }}
              transition={{ duration: 0.35 }}
              style={{ textAlign: "center", marginBottom: 40 }}
            >
              <h1 style={{
                fontFamily: "var(--font-serif)", fontWeight: 700,
                fontSize: "clamp(1.8rem, 4vw, 2.5rem)",
                lineHeight: 1.25, letterSpacing: "-0.02em",
                color: "var(--text-primary)", marginBottom: 12,
              }}>
                您的 AI 金融研究助手
              </h1>
              <p style={{
                color: "var(--text-tertiary)", fontSize: 15,
                maxWidth: 480, margin: "0 auto", lineHeight: 1.65,
              }}>
                输入金融分析问题，系统自动调度多路检索引擎，为您生成带来源引文的深度研报。
              </p>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Search */}
        <motion.div layout className="card" style={{ padding: 6, marginBottom: 20 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <input
              className="search-input"
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && startResearch()}
              placeholder="输入您的金融研究问题..."
              disabled={isAnalyzing}
              style={{ border: "none", background: "transparent", padding: "14px 16px" }}
            />
            <button
              className="btn-primary"
              onClick={startResearch}
              disabled={isAnalyzing || !query.trim()}
              style={{ flexShrink: 0, marginRight: 6 }}
            >
              {isAnalyzing ? "分析中…" : "开始研究"}
            </button>
          </div>
        </motion.div>

        {/* Example Tags */}
        <AnimatePresence>
          {phase === "idle" && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              style={{ display: "flex", flexWrap: "wrap", gap: 8, justifyContent: "center", marginBottom: 48 }}
            >
              {EXAMPLES.map((q) => (
                <button key={q} className="tag-btn" onClick={() => setQuery(q)}>
                  {q}
                </button>
              ))}
            </motion.div>
          )}
        </AnimatePresence>

        {/* Streaming Timeline */}
        <AnimatePresence>
          {timeline.length > 0 && (
            <motion.div
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.3 }}
              className="card"
              style={{ padding: "20px 24px", marginBottom: 24 }}
            >
              <div style={{
                display: "flex", alignItems: "center", gap: 8,
                marginBottom: 16, paddingBottom: 12,
                borderBottom: "1px solid var(--border-light)",
              }}>
                <span style={{
                  fontSize: 13, fontWeight: 600,
                  color: "var(--text-secondary)",
                }}>研究进度</span>
                {isAnalyzing && (
                  <span style={{
                    width: 6, height: 6, borderRadius: "50%",
                    background: "var(--accent-warm)",
                    animation: "pulse-dot 1.2s ease-in-out infinite",
                    display: "inline-block",
                  }} />
                )}
              </div>
              <div ref={scrollRef} style={{ maxHeight: 320, overflowY: "auto" }}>
                {timeline.map((entry, i) => (
                  <motion.div
                    key={i}
                    initial={{ opacity: 0, x: -6 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ duration: 0.2 }}
                    className="timeline-entry"
                  >
                    <div className="timeline-dot" style={{ background: dotColor(entry.type) }} />
                    <div>
                      <span className="timeline-text">{entry.text}</span>
                      <span style={{
                        fontSize: 11, color: "var(--text-tertiary)",
                        marginLeft: 8,
                      }}>{entry.timestamp}</span>
                    </div>
                  </motion.div>
                ))}
                {isAnalyzing && (
                  <motion.div
                    animate={{ opacity: [0.4, 1, 0.4] }}
                    transition={{ duration: 1.5, repeat: Infinity }}
                    style={{ fontSize: 13, color: "var(--text-tertiary)", paddingTop: 8, paddingLeft: 20 }}
                  >
                    处理中…
                  </motion.div>
                )}
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Report */}
        <AnimatePresence>
          {report && (
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.45, ease: "easeOut" }}
              className="card"
              style={{ padding: "32px 36px" }}
            >
              <div style={{
                display: "flex", alignItems: "center", justifyContent: "space-between",
                marginBottom: 24, paddingBottom: 16,
                borderBottom: "1px solid var(--border-light)",
              }}>
                <h2 style={{
                  fontFamily: "var(--font-serif)", fontWeight: 700,
                  fontSize: 18, color: "var(--text-primary)",
                }}>
                  深度研究报告
                </h2>
                <span style={{
                  fontSize: 11, fontWeight: 600,
                  color: "var(--accent-green)",
                  background: "rgba(5, 150, 105, 0.08)",
                  padding: "4px 10px", borderRadius: 999,
                }}>
                  已完成
                </span>
              </div>
              <div className="report-content">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {report}
                </ReactMarkdown>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      {/* Footer */}
      <footer style={{
        textAlign: "center", padding: "20px 0",
        borderTop: "1px solid var(--border-light)",
        fontSize: 12, color: "var(--text-tertiary)",
      }}>
        FinDeepResearch © 2025 — Powered by LangGraph + FastAPI
      </footer>
    </div>
  );
}
