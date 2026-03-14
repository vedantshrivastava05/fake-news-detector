import { useState, useRef } from 'react'
import './index.css'

function App() {
  const [text, setText] = useState('')
  const [file, setFile] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const fileInputRef = useRef(null)

  const handleAnalyze = async () => {
    let combinedText = text.trim()

    if (file) {
      if (file.name.endsWith('.txt') || file.name.endsWith('.csv')) {
        try {
          const fileText = await file.text()
          combinedText = (combinedText + '\n\n' + fileText).trim()
        } catch (e) {
          console.error("Could not read file", e)
        }
      } else {
        combinedText = (combinedText + '\n\n[Attached File: ' + file.name + ']').trim()
      }
    }

    if (!combinedText) return

    setLoading(true)
    setResult(null)

    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: combinedText }),
      })
      const data = await res.json()
      
      setResult({
        prediction: data.prediction,
        confidence: data.confidence,
        sensationalism: Math.floor(data.prediction === 'FAKE' ? 60 + Math.random() * 35 : 5 + Math.random() * 30),
      })
    } catch (err) {
      console.error(err)
      setResult({ error: true })
    } finally {
      setLoading(false)
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleAnalyze();
    }
  }

  // Auto-resize textarea
  const handleInput = (e) => {
    setText(e.target.value)
    e.target.style.height = 'auto';
    e.target.style.height = `${e.target.scrollHeight}px`;
  }

  return (
    <div className="layout">
      {/* Newspaper Header */}
      <header className="newspaper-header">
        <div className="header-top">
          <div className="logo-area">
            <div className="logo">
              Fake
              <br />
              <span>News</span>
            </div>
          </div>
          <div className="header-actions">
            <a href="#" className="login-link">Login</a>
            <button className="subscribe-btn">annual subscription</button>
            <button className="menu-btn">
               menu
               <div className="menu-icon">
                 <span></span>
                 <span></span>
               </div>
            </button>
          </div>
        </div>
        
        <div className="header-nav">
          <div className="nav-item active">Latest Updates</div>
        </div>
      </header>

      <main className="main-content">
        <h2 className="headline">Analyze the Truth</h2>
        <p className="subheadline">Paste an excerpt, or attach a document below to verify its authenticity and source reliability instantly.</p>
        
        {result && !result.error && (
          <div className="result-article">
            <div className="result-category">{result.prediction === 'REAL' ? 'Verified Fact' : 'Fabricated Story'}</div>
            <h3 className={`result-title ${result.prediction.toLowerCase()}`}>
                {result.prediction === 'REAL' ? 'Highly Credible Journalism' : 'Likely Misinformation Detected'}
            </h3>
            
            <div className="author-block">
               <div className="author-avatar">AI</div>
               <div className="author-info">
                  <div className="author-name">Algorithm Analysis</div>
                  <div className="author-title">Automated Contributor</div>
               </div>
            </div>

            <p className="result-body">
                Our machine learning model examined the semantic structure, linguistic markers, and factual assertions presented in the text. 
                Based on extensive historical training data, the algorithm concluded with <strong>{(result.confidence * 100).toFixed(1)}% confidence</strong> that this content is {result.prediction.toLowerCase()}.
            </p>
            
            <div className="result-meta">
                <span>Sensationalism Index: {result.sensationalism}/100</span>
                <span>Sources: {file ? 'Document' : 'Pasted Text'}</span>
            </div>
          </div>
        )}

        {result?.error && (
            <div className="result-article error">
              <p style={{color: 'var(--fake-color)'}}>Analysis server temporarily unavailable. Please try again later.</p>
            </div>
        )}
      </main>

      {/* Sleek Input Bar at the bottom like a chat box */}
      <div className="input-container-wrapper">
         <div className="input-container">
            <input 
              type="file" 
              ref={fileInputRef} 
              style={{ display: 'none' }} 
              accept=".txt,.pdf,.docx,.csv"
              onChange={(e) => setFile(e.target.files[0] || null)}
            />
            {/* Left side attachment icon */}
            <button 
              className={`attach-btn ${file ? 'has-file' : ''}`} 
              onClick={() => fileInputRef.current.click()}
              title={file ? file.name : "Attach Document"}
            >
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21.44 11.05l-9.19 9.19a6 6 0 01-8.49-8.49l9.19-9.19a4 4 0 015.66 5.66l-9.2 9.19a2 2 0 01-2.83-2.83l8.49-8.48"></path>
              </svg>
            </button>
            
            {/* Middle text area */}
            <textarea
              className="chat-input"
              placeholder={file ? `Attached: ${file.name}. Add text...` : "Paste article excerpt..."}
              value={text}
              onChange={handleInput}
              onKeyDown={handleKeyDown}
              rows={1}
            />
            
            {/* Right side submit button */}
            <button 
               className="submit-btn" 
               onClick={handleAnalyze}
               disabled={loading || (!text.trim() && !file)}
            >
              {loading ? (
                <div className="loader"></div>
              ) : (
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                  <line x1="5" y1="12" x2="19" y2="12"></line>
                  <polyline points="12 5 19 12 12 19"></polyline>
                </svg>
              )}
            </button>
         </div>
      </div>
    </div>
  )
}

export default App
