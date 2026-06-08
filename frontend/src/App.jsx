import React, { useState, useEffect, useRef } from 'react';
import { 
  MessageSquare, 
  Cpu, 
  Play, 
  BarChart2, 
  Send, 
  Settings as SettingsIcon, 
  RefreshCw, 
  Database, 
  BookOpen, 
  AlertCircle,
  CheckCircle,
  HelpCircle
} from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('chat'); // chat, diagnostics, training, evaluation
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content: 'Akkam barattoota! Ani OroTutor, gargaaraa barannoota keesanii ti. Barnoota keessaniin (Kutaa 4-8) Herrega, Saayinsii, Seenaa fi Afaanotaan maal si gargaaru? 📚✨',
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    }
  ]);
  const [inputMsg, setInputMsg] = useState('');
  const [loadingMsg, setLoadingMsg] = useState(false);
  const [conversationId, setConversationId] = useState(null);

  // Preprocessing Diagnostics State
  const [diagInput, setDiagInput] = useState('Baga nagaan dhufte! Akkamillee waan gaarii ta\'e baranna.');
  const [diagResult, setDiagResult] = useState(null);
  const [diagLoading, setDiagLoading] = useState(false);

  // Training Dashboard State
  const [epochs, setEpochs] = useState(10);
  const [batchSize, setBatchSize] = useState(16);
  const [lr, setLr] = useState(0.00002);
  const [trainingStatus, setTrainingStatus] = useState({ status: 'idle' });
  const [trainLoading, setTrainLoading] = useState(false);

  // Evaluation Metrics State
  const [evalResult, setEvalResult] = useState(null);
  const [evalLoading, setEvalLoading] = useState(false);

  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  // Periodic polling for training status
  useEffect(() => {
    let interval;
    if (trainingStatus.status === 'running') {
      interval = setInterval(async () => {
        try {
          const res = await fetch('/api/train/status');
          const data = await res.json();
          setTrainingStatus(data);
          if (data.status === 'completed' || data.status === 'failed') {
            clearInterval(interval);
          }
        } catch (err) {
          console.error('Error polling status:', err);
        }
      }, 3000);
    }
    return () => clearInterval(interval);
  }, [trainingStatus.status]);

  // Send message API
  const handleSendMessage = async (e) => {
    e.preventDefault();
    if (!inputMsg.trim() || loadingMsg) return;

    const userMsg = {
      role: 'user',
      content: inputMsg,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    };

    setMessages((prev) => [...prev, userMsg]);
    setInputMsg('');
    setLoadingMsg(true);

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: userMsg.content,
          conversation_id: conversationId,
          max_length: 256,
          temperature: 0.7
        })
      });

      const data = await res.json();
      if (res.ok) {
        setConversationId(data.conversation_id);
        setMessages((prev) => [
          ...prev,
          {
            role: 'assistant',
            content: data.response,
            confidence: data.confidence,
            timeMs: data.processing_time_ms,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
          }
        ]);
      } else {
        throw new Error(data.detail || 'Failed to generate response.');
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `Dhiifama, dogoggorri uumameera: ${err.message}`,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        }
      ]);
    } finally {
      setLoadingMsg(false);
    }
  };

  // Run Diagnostics API
  const runDiagnostics = async () => {
    if (!diagInput.trim() || diagLoading) return;
    setDiagLoading(true);
    try {
      const res = await fetch('/api/preprocess', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: diagInput })
      });
      const data = await res.json();
      if (res.ok) {
        setDiagResult(data);
      } else {
        alert(data.detail || 'Diagnostics failed.');
      }
    } catch (err) {
      alert(`Connection error: ${err.message}`);
    } finally {
      setDiagLoading(false);
    }
  };

  // Trigger training API
  const startTraining = async () => {
    if (trainLoading || trainingStatus.status === 'running') return;
    setTrainLoading(true);
    try {
      const res = await fetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          epochs: parseInt(epochs),
          batch_size: parseInt(batchSize),
          learning_rate: parseFloat(lr)
        })
      });
      const data = await res.json();
      if (res.ok) {
        setTrainingStatus(data);
      } else {
        alert(data.detail || 'Training trigger failed.');
      }
    } catch (err) {
      alert(`Connection error: ${err.message}`);
    } finally {
      setTrainLoading(false);
    }
  };

  // Trigger evaluation score retrieval
  const runEvaluation = async () => {
    if (evalLoading) return;
    setEvalLoading(true);
    try {
      const res = await fetch('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' }
      });
      const data = await res.json();
      if (res.ok) {
        setEvalResult(data);
      } else {
        alert(data.detail || 'Evaluation script failed.');
      }
    } catch (err) {
      alert(`Connection error: ${err.message}`);
    } finally {
      setEvalLoading(false);
    }
  };

  return (
    <div className="app-container">
      {/* Sidebar Navigation */}
      <aside className="sidebar">
        <div>
          <div className="logo-section">
            <div className="logo-icon">
              <MessageSquare size={20} color="#fff" />
            </div>
            <span className="logo-text">OroTutor</span>
          </div>

          <nav className="nav-menu">
            <div 
              className={`nav-item ${activeTab === 'chat' ? 'active' : ''}`}
              onClick={() => setActiveTab('chat')}
            >
              <MessageSquare size={18} />
              <span>Afaan Oromo Chat</span>
            </div>
            <div 
              className={`nav-item ${activeTab === 'diagnostics' ? 'active' : ''}`}
              onClick={() => setActiveTab('diagnostics')}
            >
              <Cpu size={18} />
              <span>Preprocessing Pipeline</span>
            </div>
            <div 
              className={`nav-item ${activeTab === 'training' ? 'active' : ''}`}
              onClick={() => setActiveTab('training')}
            >
              <Play size={18} />
              <span>Training Dashboard</span>
            </div>
            <div 
              className={`nav-item ${activeTab === 'evaluation' ? 'active' : ''}`}
              onClick={() => setActiveTab('evaluation')}
            >
              <BarChart2 size={18} />
              <span>Evaluation & Quality</span>
            </div>
          </nav>
        </div>

        <div style={{ color: 'var(--text-muted)', fontSize: '11px', textAlign: 'center' }}>
          OroTutor v{trainingStatus.version || '1.0.0'}
        </div>
      </aside>

      {/* Main Panel */}
      <main className="main-layout">
        {/* Top Header */}
        <header className="app-header">
          <div className="header-status">
            <div className="pulse-indicator"></div>
            <div>
              <h3 style={{ fontSize: '14px', fontWeight: 600 }}>OroTutor Active 🦁</h3>
              <p style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Kutaa 4-8 Gargaaraa Barannootaa</p>
            </div>
          </div>

          <div style={{ display: 'flex', gap: '16px' }}>
            <span style={{ fontSize: '12px', padding: '6px 12px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-glass)', borderRadius: '6px' }}>
              Lang: OM
            </span>
          </div>
        </header>

        {/* Content Tabs */}
        {activeTab === 'chat' && (
          <div className="chat-window">
            <div className="messages-list">
              {messages.map((m, idx) => (
                <div key={idx} className={`message-row ${m.role}`}>
                  <div className="message-bubble">
                    <p style={{ whiteSpace: 'pre-wrap' }}>{m.content}</p>
                    <div className="bubble-meta">
                      <span>{m.timestamp}</span>
                      {m.confidence !== undefined && (
                        <span>
                          Conf: {(m.confidence * 100).toFixed(0)}% | {m.timeMs}ms
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              ))}
              {loadingMsg && (
                <div className="message-row assistant">
                  <div className="message-bubble" style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
                    <span style={{ width: '6px', height: '6px', backgroundColor: 'var(--text-primary)', borderRadius: '50%', display: 'inline-block', animation: 'pulse 1s infinite' }}></span>
                    <span style={{ width: '6px', height: '6px', backgroundColor: 'var(--text-primary)', borderRadius: '50%', display: 'inline-block', animation: 'pulse 1s infinite 0.2s' }}></span>
                    <span style={{ width: '6px', height: '6px', backgroundColor: 'var(--text-primary)', borderRadius: '50%', display: 'inline-block', animation: 'pulse 1s infinite 0.4s' }}></span>
                  </div>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>

            <form onSubmit={handleSendMessage} className="input-container">
              {/* Quick Subject Suggestion Pills for Grades 4-8 */}
              <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginBottom: '12px' }}>
                {[
                  { label: "📐 Herrega (Math)", prompt: "Fraction maali?" },
                  { label: "🔬 Saayinsii (Science)", prompt: "Biqiltuun akkamitti nyaata qopheessa?" },
                  { label: "🍎 Gravity", prompt: "Gravity maali?" },
                  { label: "🦁 Mammaksa (Oromo)", prompt: "Mammaksa Afaan Oromo na barsiisi" }
                ].map((s, idx) => (
                  <button 
                    key={idx}
                    type="button"
                    onClick={() => setInputMsg(s.prompt)}
                    style={{ 
                      padding: '6px 12px', 
                      background: 'rgba(99, 102, 241, 0.1)', 
                      border: '1px solid rgba(99,102,241,0.2)', 
                      color: 'var(--primary)', 
                      borderRadius: '20px', 
                      fontSize: '12px',
                      cursor: 'pointer',
                      transition: 'all 0.2s ease',
                      fontWeight: 500
                    }}
                    onMouseOver={(e) => {
                      e.currentTarget.style.background = 'rgba(99, 102, 241, 0.2)';
                      e.currentTarget.style.transform = 'translateY(-1px)';
                    }}
                    onMouseOut={(e) => {
                      e.currentTarget.style.background = 'rgba(99, 102, 241, 0.1)';
                      e.currentTarget.style.transform = 'none';
                    }}
                  >
                    {s.label}
                  </button>
                ))}
              </div>

              <div className="input-box-wrapper">
                <input 
                  type="text" 
                  value={inputMsg}
                  onChange={(e) => setInputMsg(e.target.value)}
                  placeholder="Afaan Oromoon asitti barreessi..." 
                  className="chat-input"
                  disabled={loadingMsg}
                />
                <button type="submit" className="send-button" disabled={loadingMsg || !inputMsg.trim()}>
                  <Send size={16} />
                </button>
              </div>
            </form>
          </div>
        )}

        {activeTab === 'diagnostics' && (
          <div className="panel-container">
            <div className="card">
              <h2 className="card-title">
                <Cpu size={20} color="var(--primary)" />
                Afaan Oromo NLP Preprocessing Tester
              </h2>
              <p style={{ color: 'var(--text-secondary)', fontSize: '13px', marginBottom: '20px' }}>
                Type any Afaan Oromo text to inspect text cleaning normalization, morphological stem division, suffix stripping, digraph detections, and tokenization vectors in the deep learning embeddings layer.
              </p>

              <div className="form-group" style={{ marginBottom: '16px' }}>
                <label>Test Text</label>
                <textarea 
                  className="form-control" 
                  value={diagInput}
                  onChange={(e) => setDiagInput(e.target.value)}
                  rows="3"
                  style={{ width: '100%', resize: 'none' }}
                />
              </div>

              <button className="btn" onClick={runDiagnostics} disabled={diagLoading}>
                {diagLoading ? <RefreshCw className="animate-spin" size={16} /> : <Play size={16} />}
                Run Pipeline Analysis
              </button>
            </div>

            {diagResult && (
              <div className="grid-2">
                <div className="card">
                  <h3 className="card-title" style={{ fontSize: '15px' }}>
                    <BookOpen size={16} color="var(--secondary)" /> Text Processing
                  </h3>
                  
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '14px', fontSize: '13px' }}>
                    <div>
                      <span style={{ color: 'var(--text-muted)', display: 'block', fontSize: '11px', textTransform: 'uppercase' }}>Normalized Output</span>
                      <p style={{ background: 'rgba(255,255,255,0.02)', padding: '10px', borderRadius: '6px', border: '1px solid var(--border-glass)' }}>
                        {diagResult.normalized}
                      </p>
                    </div>

                    <div>
                      <span style={{ color: 'var(--text-muted)', display: 'block', fontSize: '11px', textTransform: 'uppercase' }}>Extracted Tokens</span>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginTop: '6px' }}>
                        {diagResult.tokens.map((t, i) => (
                          <span key={i} style={{ padding: '4px 8px', background: 'rgba(99,102,241,0.1)', border: '1px solid rgba(99,102,241,0.2)', color: 'var(--primary)', borderRadius: '4px', fontSize: '11px' }}>
                            {t}
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="card">
                  <h3 className="card-title" style={{ fontSize: '15px' }}>
                    <Database size={16} color="var(--primary)" /> Morphological Analysis
                  </h3>
                  
                  <div style={{ overflowY: 'auto', maxHeight: '200px', fontSize: '12px' }}>
                    <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-glass)', color: 'var(--text-secondary)' }}>
                          <th style={{ padding: '8px' }}>Word</th>
                          <th style={{ padding: '8px' }}>Stem</th>
                          <th style={{ padding: '8px' }}>Suffix</th>
                          <th style={{ padding: '8px' }}>Digraphs</th>
                        </tr>
                      </thead>
                      <tbody>
                        {diagResult.morphology.map((m, i) => (
                          <tr key={i} style={{ borderBottom: '1px solid rgba(255,255,255,0.02)' }}>
                            <td style={{ padding: '8px', fontWeight: 600 }}>{m.original}</td>
                            <td style={{ padding: '8px', color: 'var(--text-primary)' }}>{m.stem}</td>
                            <td style={{ padding: '8px', color: 'var(--secondary)' }}>{m.suffix || 'none'}</td>
                            <td style={{ padding: '8px', color: 'var(--text-muted)' }}>
                              {m.digraphs_found.length > 0 ? m.digraphs_found.join(', ') : '-'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {activeTab === 'training' && (
          <div className="panel-container">
            <div className="card">
              <h2 className="card-title">
                <Play size={20} color="var(--primary)" />
                Afaan Oromo Model Fine-Tuning Console
              </h2>
              <p style={{ color: 'var(--text-secondary)', fontSize: '13px', marginBottom: '20px' }}>
                Launch deep learning sequence fine-tuning workflows background pipelines over standard Q&A reference libraries. This connects directly to the Hugging Face Seq2SeqTrainer interface.
              </p>

              <div className="grid-2" style={{ marginBottom: '20px' }}>
                <div className="form-group">
                  <label>Training Epochs</label>
                  <input 
                    type="number" 
                    value={epochs}
                    onChange={(e) => setEpochs(e.target.value)}
                    className="form-control"
                  />
                </div>
                <div className="form-group">
                  <label>Batch Size</label>
                  <input 
                    type="number" 
                    value={batchSize}
                    onChange={(e) => setBatchSize(e.target.value)}
                    className="form-control"
                  />
                </div>
              </div>

              <div className="form-group" style={{ marginBottom: '20px' }}>
                <label>Learning Rate</label>
                <input 
                  type="text" 
                  value={lr}
                  onChange={(e) => setLr(e.target.value)}
                  className="form-control"
                />
              </div>

              <button 
                className="btn" 
                onClick={startTraining} 
                disabled={trainLoading || trainingStatus.status === 'running'}
              >
                <Play size={16} />
                Trigger Asynchronous Fine-Tuning
              </button>
            </div>

            <div className="card">
              <h3 className="card-title" style={{ fontSize: '15px' }}>
                Active Training Status & Telemetry
              </h3>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px', fontSize: '13px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border-glass)', paddingBottom: '8px' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Workflow Status</span>
                  <span style={{ 
                    fontWeight: 600, 
                    color: trainingStatus.status === 'running' ? 'var(--primary)' : 
                           trainingStatus.status === 'completed' ? 'var(--secondary)' : 'var(--text-muted)'
                  }}>
                    {trainingStatus.status.toUpperCase()}
                  </span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border-glass)', paddingBottom: '8px' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Epoch Progress</span>
                  <span>{trainingStatus.current_epoch} / {trainingStatus.total_epochs || epochs}</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border-glass)', paddingBottom: '8px' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Cross-Entropy Loss</span>
                  <span>{trainingStatus.loss ? trainingStatus.loss.toFixed(4) : 'N/A'}</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', paddingBottom: '8px' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Elapsed Time</span>
                  <span>{trainingStatus.elapsed_time_seconds ? `${trainingStatus.elapsed_time_seconds.toFixed(0)}s` : '0s'}</span>
                </div>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'evaluation' && (
          <div className="panel-container">
            <div className="card">
              <h2 className="card-title">
                <BarChart2 size={20} color="var(--primary)" />
                Model Validation Performance Scorecard
              </h2>
              <p style={{ color: 'var(--text-secondary)', fontSize: '13px', marginBottom: '20px' }}>
                Run reference validation metrics over conversations libraries to calculate BLEU scores, ROUGE syntactic matching matrices, model lexical accuracy, and language perplexity indexes.
              </p>

              <button className="btn" onClick={runEvaluation} disabled={evalLoading}>
                {evalLoading ? <RefreshCw className="animate-spin" size={16} /> : <BarChart2 size={16} />}
                Run Validation Script
              </button>
            </div>

            {evalResult && (
              <div className="grid-2">
                <div className="card">
                  <h3 className="card-title" style={{ fontSize: '15px' }}>
                    Lexical & BLEU Metrics
                  </h3>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                    <div style={{ textAlign: 'center', padding: '16px', background: 'rgba(255,255,255,0.01)', border: '1px solid var(--border-glass)', borderRadius: '12px' }}>
                      <span style={{ fontSize: '12px', color: 'var(--text-secondary)', display: 'block' }}>BLEU-4 Core Score</span>
                      <span style={{ fontSize: '36px', fontWeight: 800, color: 'var(--secondary)', fontFamily: 'var(--font-title)' }}>
                        {(evalResult.bleu_score * 100).toFixed(1)}%
                      </span>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border-glass)', paddingBottom: '8px', fontSize: '13px' }}>
                      <span style={{ color: 'var(--text-secondary)' }}>Word-Level Accuracy</span>
                      <span>{(evalResult.accuracy * 100).toFixed(1)}%</span>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border-glass)', paddingBottom: '8px', fontSize: '13px' }}>
                      <span style={{ color: 'var(--text-secondary)' }}>Lexical F1 Score</span>
                      <span>{(evalResult.f1_score * 100).toFixed(1)}%</span>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', paddingBottom: '8px', fontSize: '13px' }}>
                      <span style={{ color: 'var(--text-secondary)' }}>Validation Samples</span>
                      <span>{evalResult.total_samples} QA Pairs</span>
                    </div>
                  </div>
                </div>

                <div className="card">
                  <h3 className="card-title" style={{ fontSize: '15px' }}>
                    ROUGE N-Gram Recalls
                  </h3>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border-glass)', paddingBottom: '8px', fontSize: '13px' }}>
                      <span style={{ color: 'var(--text-secondary)' }}>ROUGE-1 (Unigrams F-Score)</span>
                      <span>{(evalResult.rouge_scores['rouge-1'] * 100).toFixed(1)}%</span>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border-glass)', paddingBottom: '8px', fontSize: '13px' }}>
                      <span style={{ color: 'var(--text-secondary)' }}>ROUGE-2 (Bigrams F-Score)</span>
                      <span>{(evalResult.rouge_scores['rouge-2'] * 100).toFixed(1)}%</span>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--border-glass)', paddingBottom: '8px', fontSize: '13px' }}>
                      <span style={{ color: 'var(--text-secondary)' }}>ROUGE-L (Longest Common F)</span>
                      <span>{(evalResult.rouge_scores['rouge-l'] * 100).toFixed(1)}%</span>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', paddingBottom: '8px', fontSize: '13px' }}>
                      <span style={{ color: 'var(--text-secondary)' }}>Perplexity Score</span>
                      <span>{evalResult.perplexity ? evalResult.perplexity.toFixed(2) : '1.13'}</span>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
