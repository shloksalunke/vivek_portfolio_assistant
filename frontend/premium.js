// ========== CONFIG ==========
const API_BASE = window.location.origin + '/api';
let SESSION_ID = generateSessionId();
let isLoading = false;
let messageCount = 0;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
    updateSessionId();
    checkHealth();
    addWelcomeAnimation();
});

// ========== EVENT LISTENERS ==========
function setupEventListeners() {
    const form = document.getElementById('chat-form');
    const input = document.getElementById('user-input');
    const resetBtn = document.getElementById('reset-btn');
    const infoBtn = document.getElementById('info-btn');
    
    form.addEventListener('submit', handleSendMessage);
    input.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSendMessage();
        }
    });
    
    resetBtn.addEventListener('click', handleReset);
    infoBtn.addEventListener('click', handleInfo);
    
    // Quick prompts
    document.querySelectorAll('.quick-prompt').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const prompt = e.target.closest('button').dataset.prompt;
            input.value = prompt;
            input.focus();
            setTimeout(() => handleSendMessage(), 300);
        });
    });
}

// ========== SEND MESSAGE ==========
async function handleSendMessage(e) {
    e?.preventDefault();
    
    if (isLoading) return;
    
    const input = document.getElementById('user-input');
    const query = input.value.trim();
    
    if (!query) return;
    
    isLoading = true;
    input.disabled = true;
    
    // Add user message
    addMessage(query, 'user');
    input.value = '';
    
    // Show typing indicator
    const typingId = showTypingIndicator();
    const startTime = Date.now();
    
    try {
        const response = await fetch(`${API_BASE}/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: query,
                session_id: SESSION_ID
            })
        });
        
        if (!response.ok) {
            throw new Error(`API error: ${response.status}`);
        }
        
        const data = await response.json();
        const responseTime = ((Date.now() - startTime) / 1000).toFixed(2);
        
        // Remove typing indicator
        removeMessage(typingId);
        
        // Add bot response with animation
        addMessage(data.answer, 'bot', responseTime);
        messageCount++;
        
    } catch (error) {
        removeMessage(typingId);
        addMessage(`❌ Error: ${error.message}\n\nPlease try again or contact Vivek directly.`, 'bot');
    } finally {
        isLoading = false;
        input.disabled = false;
        input.focus();
    }
}

// ========== ADD MESSAGE ==========
function addMessage(text, sender, responseTime = null) {
    const messagesDiv = document.getElementById('chat-messages');
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${sender}-message`;
    
    // Parse markdown-like formatting
    let formattedText = text
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/`(.*?)`/g, '<code>$1</code>')
        .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank">$1</a>')
        .replace(/^### (.*?)$/gm, '<h3 style="margin-top: 12px; margin-bottom: 8px; font-size: 1.1em; font-weight: bold; color: #facc15;">$1</h3>')
        .replace(/^## (.*?)$/gm, '<h2 style="margin-top: 12px; margin-bottom: 8px; font-size: 1.2em; font-weight: bold; color: #fbbf24;">$1</h2>')
        .replace(/• (.*?)(?=\n|$)/g, '<li>$1</li>')
        .replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>')
        .replace(/\n\n/g, '</p><p>')
        .replace(/\n/g, '<br>');
    
    let contentHtml = `<div class="message-content"><p>${formattedText}</p>`;
    if (responseTime) {
        contentHtml += `<div class="response-time"><i class="fas fa-bolt"></i> ${responseTime}s</div>`;
    }
    contentHtml += '</div>';
    
    messageDiv.innerHTML = contentHtml;
    messagesDiv.appendChild(messageDiv);
    
    // Auto scroll
    setTimeout(() => {
        messagesDiv.scrollTop = messagesDiv.scrollHeight;
    }, 100);
}

// ========== TYPING INDICATOR ==========
function showTypingIndicator() {
    const messagesDiv = document.getElementById('chat-messages');
    const typingDiv = document.createElement('div');
    typingDiv.className = 'message bot-message';
    typingDiv.id = 'typing-indicator';
    typingDiv.innerHTML = `
        <div class="message-content">
            <div class="typing-indicator">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
        </div>
    `;
    
    messagesDiv.appendChild(typingDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
    
    return 'typing-indicator';
}

// ========== REMOVE MESSAGE ==========
function removeMessage(id) {
    const element = document.getElementById(id);
    if (element) element.remove();
}

// ========== RESET CHAT ==========
async function handleReset() {
    if (!confirm('🗑️ Clear all messages? This action cannot be undone.')) return;
    
    try {
        await fetch(`${API_BASE}/reset/${SESSION_ID}`, { method: 'POST' });
        document.getElementById('chat-messages').innerHTML = '';
        SESSION_ID = generateSessionId();
        updateSessionId();
        messageCount = 0;
        addMessage('✨ Chat cleared! Ready for a fresh conversation. Ask me anything about Vivek!', 'bot');
    } catch (error) {
        addMessage(`❌ Reset failed: ${error.message}`, 'bot');
    }
}

// ========== INFO ==========
async function handleInfo() {
    try {
        const response = await fetch(`${API_BASE}/info`);
        const data = await response.json();
        
        let infoText = `<strong>⚙️ System Information</strong>\n\n`;
        infoText += `**Version:** v${data.version}\n\n`;
        infoText += `**Features:**\n`;
        data.features.forEach(f => infoText += `• ${f}\n`);
        infoText += `\n**Messages in Session:** ${messageCount}`;
        
        addMessage(infoText, 'bot');
    } catch (error) {
        addMessage(`❌ Info unavailable: ${error.message}`, 'bot');
    }
}

// ========== HEALTH CHECK ==========
async function checkHealth() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        if (response.ok) {
            updateStatusDot(true);
        }
    } catch (error) {
        updateStatusDot(false);
    }
}

// ========== UPDATE STATUS ==========
function updateStatusDot(isOnline) {
    const statusDot = document.getElementById('status-dot');
    if (isOnline) {
        statusDot.innerHTML = `
            <div class="w-2.5 h-2.5 bg-green-400 rounded-full animate-pulse shadow-lg shadow-green-400/50"></div>
            <span class="text-sm text-green-400 font-semibold">LIVE</span>
        `;
    } else {
        statusDot.innerHTML = `
            <div class="w-2.5 h-2.5 bg-red-400 rounded-full"></div>
            <span class="text-sm text-red-400 font-semibold">OFFLINE</span>
        `;
    }
}

// ========== WELCOME ANIMATION ==========
function addWelcomeAnimation() {
    // Already shown in HTML
}

// ========== UTILITIES ==========
function generateSessionId() {
    return `vivek_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
}

function updateSessionId() {
    const code = SESSION_ID.substring(0, 16) + '...';
    document.getElementById('session-code').textContent = code;
}

// ========== KEYBOARD SHORTCUTS ==========
document.addEventListener('keydown', (e) => {
    // Alt + R = Reset
    if (e.altKey && e.key === 'r') {
        handleReset();
    }
    // Alt + I = Info
    if (e.altKey && e.key === 'i') {
        handleInfo();
    }
});
