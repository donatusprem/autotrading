#!/bin/bash
# ============================================================
# GitHub Setup Script — One-time run to get the bot on GitHub
# Run from inside the nifty_trader/ directory:
#   chmod +x scripts/setup_github.sh
#   ./scripts/setup_github.sh
# ============================================================

set -e  # Exit on any error

echo ""
echo "=================================================="
echo "  NIFTY Auto-Trader — GitHub Setup"
echo "=================================================="
echo ""

# --- Check git is installed ---
if ! command -v git &> /dev/null; then
    echo "❌ git not found. Install it first."
    exit 1
fi

# --- Check if already a git repo ---
if [ -d ".git" ]; then
    echo "ℹ️  Already a git repo. Skipping init."
else
    git init
    echo "✅ Git repository initialized."
fi

# --- Set up .env from example if not exists ---
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "✅ Created .env from .env.example"
    echo "⚠️  IMPORTANT: Edit .env with your Kite API key and Telegram token before running!"
fi

# --- Create placeholder files to keep empty dirs in git ---
touch data/.gitkeep
touch logs/.gitkeep
touch ml/models/.gitkeep
echo "✅ Created .gitkeep files for empty directories."

# --- Initial commit ---
git add .
git commit -m "🚀 Initial commit: NIFTY Auto-Trader v1.0

Fully automated NIFTY 50 options trading system:
- HMM + rule-based regime classification (5 regimes)
- FVG + Order Block detection
- 5-stage capital management (₹1800 → ₹2L+)
- Adaptive ML parameter optimization
- Risk manager with hard SL rules
- Kite Connect API integration
- Telegram trade alerts"

echo ""
echo "✅ Initial commit done."
echo ""

# --- GitHub remote setup ---
echo "Now let's connect to GitHub."
echo ""
echo "Step 1: Create a NEW PRIVATE repo on GitHub:"
echo "  → https://github.com/new"
echo "  → Name: nifty-auto-trader"
echo "  → Make it PRIVATE (your API keys live here even in .env)"
echo "  → Do NOT initialize with README"
echo ""
read -p "Paste your GitHub repo URL (e.g. https://github.com/yourusername/nifty-auto-trader.git): " REPO_URL

if [ -z "$REPO_URL" ]; then
    echo "❌ No URL provided. Run this manually:"
    echo "   git remote add origin YOUR_REPO_URL"
    echo "   git push -u origin main"
    exit 1
fi

git remote add origin "$REPO_URL"
git branch -M main
git push -u origin main

echo ""
echo "=================================================="
echo "✅ Done! Your bot is on GitHub."
echo ""
echo "NEXT STEPS:"
echo "  1. Edit .env with your Kite API key + Telegram token"
echo "  2. pip install -r requirements.txt"
echo "  3. Subscribe to Kite Connect API at https://kite.trade (₹500/month)"
echo "  4. Create Telegram bot via @BotFather"
echo "  5. Run in paper mode first: python main.py --paper"
echo "  6. When confident: python main.py"
echo "=================================================="
