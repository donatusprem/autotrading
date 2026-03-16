"""
Backtest Report Generator

Produces a self-contained HTML file with interactive charts using Chart.js (CDN).
Single HTML output with no external file dependencies.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

from backtest import BacktestResults, BacktestTrade


def generate_html_report(results: BacktestResults, output_path: str):
    """
    Generate a beautiful, self-contained interactive HTML report.

    Args:
        results: BacktestResults dataclass with all metrics and trades
        output_path: Output file path for HTML report
    """
    html_content = _build_html(results)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(html_content, encoding="utf-8")
    print(f"✓ Report generated: {output_file}")


def _build_html(results: BacktestResults) -> str:
    """Build complete HTML document."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NIFTY Auto-Trader Backtest Report</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            background: #0d1117;
            color: #c9d1d9;
            line-height: 1.6;
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }}

        header {{
            text-align: center;
            margin-bottom: 40px;
            border-bottom: 1px solid #30363d;
            padding-bottom: 30px;
        }}

        h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
            color: #58a6ff;
        }}

        .period {{
            font-size: 0.95em;
            color: #8b949e;
            margin-bottom: 20px;
        }}

        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 15px;
            margin-bottom: 40px;
        }}

        .kpi-card {{
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 6px;
            padding: 20px;
            text-align: center;
        }}

        .kpi-label {{
            font-size: 0.85em;
            color: #8b949e;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
        }}

        .kpi-value {{
            font-size: 2em;
            font-weight: bold;
            font-family: 'Courier New', monospace;
            margin-bottom: 5px;
        }}

        .kpi-good {{
            color: #238636;
        }}

        .kpi-bad {{
            color: #da3633;
        }}

        .kpi-neutral {{
            color: #58a6ff;
        }}

        .status {{
            font-size: 0.75em;
            margin-top: 8px;
            padding-top: 8px;
            border-top: 1px solid #30363d;
        }}

        .status-good {{
            color: #238636;
        }}

        .status-bad {{
            color: #da3633;
        }}

        .section {{
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 6px;
            padding: 25px;
            margin-bottom: 30px;
        }}

        .section-title {{
            font-size: 1.3em;
            color: #58a6ff;
            margin-bottom: 20px;
            border-bottom: 1px solid #30363d;
            padding-bottom: 15px;
        }}

        .chart-container {{
            position: relative;
            height: 350px;
            margin-bottom: 30px;
            padding: 15px;
            background: #0d1117;
            border-radius: 4px;
        }}

        .chart-container.small {{
            height: 280px;
        }}

        .stats-row {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }}

        .stat-box {{
            background: #0d1117;
            border: 1px solid #30363d;
            padding: 15px;
            border-radius: 4px;
        }}

        .stat-label {{
            font-size: 0.85em;
            color: #8b949e;
            margin-bottom: 5px;
        }}

        .stat-value {{
            font-size: 1.4em;
            font-family: 'Courier New', monospace;
            font-weight: bold;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9em;
        }}

        table th {{
            background: #0d1117;
            color: #58a6ff;
            padding: 12px;
            text-align: left;
            border-bottom: 2px solid #30363d;
            font-weight: 600;
            font-family: 'Courier New', monospace;
        }}

        table td {{
            padding: 12px;
            border-bottom: 1px solid #30363d;
            font-family: 'Courier New', monospace;
        }}

        table tr:hover {{
            background: #0d1117;
        }}

        table tr.win {{
            background: rgba(35, 134, 54, 0.1);
        }}

        table tr.loss {{
            background: rgba(218, 54, 51, 0.1);
        }}

        .pnl-positive {{
            color: #238636;
            font-weight: bold;
        }}

        .pnl-negative {{
            color: #da3633;
            font-weight: bold;
        }}

        .footer {{
            text-align: center;
            padding: 30px 0;
            color: #8b949e;
            border-top: 1px solid #30363d;
            margin-top: 40px;
            font-size: 0.85em;
        }}

        .regime-label {{
            display: inline-block;
            padding: 4px 8px;
            border-radius: 3px;
            font-size: 0.8em;
            font-weight: bold;
        }}

        .regime-1 {{ background: #238636; color: white; }}
        .regime-2 {{ background: #1f6feb; color: white; }}
        .regime-3 {{ background: #8b949e; color: white; }}
        .regime-4 {{ background: #f85149; color: white; }}
        .regime-5 {{ background: #d29922; color: white; }}

        .no-data {{
            text-align: center;
            padding: 40px;
            color: #8b949e;
        }}

        canvas {{
            max-height: 100% !important;
        }}

        @media (max-width: 768px) {{
            .kpi-grid {{
                grid-template-columns: repeat(2, 1fr);
            }}
            .chart-container {{
                height: 280px;
            }}
            h1 {{
                font-size: 1.8em;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <header>
            <h1>📊 NIFTY Auto-Trader Backtest Report</h1>
            <p class="period">{results.backtest_period}</p>
            <p style="color: #8b949e; font-size: 0.95em;">
                Capital: ₹{results.starting_capital:,.0f} → ₹{results.ending_capital:,.0f}
            </p>
        </header>

        <!-- KPI Cards -->
        <div class="kpi-grid">
            {_render_kpi_cards(results)}
        </div>

        <!-- Charts Section -->
        {_render_charts_section(results)}

        <!-- Statistics Section -->
        {_render_stats_section(results)}

        <!-- Trade Log -->
        {_render_trade_log(results)}

        <!-- Footer -->
        <footer class="footer">
            <p>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')} | NIFTY Auto-Trader Backtester v1.0</p>
        </footer>
    </div>

    <script>
        {_generate_chart_scripts(results)}
    </script>
</body>
</html>
"""


def _render_kpi_cards(results: BacktestResults) -> str:
    """Render 6 KPI cards."""
    total_return = results.total_return_pct
    win_rate = results.win_rate
    expectancy = results.expectancy
    profit_factor = results.profit_factor
    max_dd = results.max_drawdown_pct
    sharpe = results.sharpe_ratio

    return f"""
        <div class="kpi-card">
            <div class="kpi-label">Total Return</div>
            <div class="kpi-value {'kpi-good' if total_return > 0 else 'kpi-bad'}">
                {total_return:+.2f}%
            </div>
            <div class="status {'status-good' if total_return > 0 else 'status-bad'}">
                {'TARGET: > 5% ✓' if total_return > 5 else 'TARGET: > 5%'}
            </div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Win Rate</div>
            <div class="kpi-value {'kpi-good' if win_rate >= 40 else 'kpi-bad'}">
                {win_rate:.1f}%
            </div>
            <div class="status {'status-good' if win_rate >= 40 else 'status-bad'}">
                {'TARGET: ≥40% ✓' if win_rate >= 40 else 'TARGET: ≥40%'}
            </div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Expectancy</div>
            <div class="kpi-value {'kpi-good' if expectancy > 300 else 'kpi-bad'}">
                ₹{expectancy:,.0f}
            </div>
            <div class="status {'status-good' if expectancy > 300 else 'status-bad'}">
                {'TARGET: > ₹300 ✓' if expectancy > 300 else 'TARGET: > ₹300'}
            </div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Profit Factor</div>
            <div class="kpi-value {'kpi-good' if profit_factor > 1.5 else 'kpi-bad'}">
                {profit_factor:.2f}x
            </div>
            <div class="status {'status-good' if profit_factor > 1.5 else 'status-bad'}">
                {'TARGET: > 1.5x ✓' if profit_factor > 1.5 else 'TARGET: > 1.5x'}
            </div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Max Drawdown</div>
            <div class="kpi-value {'kpi-good' if max_dd > -20 else 'kpi-bad'}">
                {max_dd:.2f}%
            </div>
            <div class="status {'status-good' if max_dd > -20 else 'status-bad'}">
                {'ACCEPTABLE' if max_dd > -20 else 'EXCESSIVE'}
            </div>
        </div>

        <div class="kpi-card">
            <div class="kpi-label">Sharpe Ratio</div>
            <div class="kpi-value {'kpi-good' if sharpe > 1 else 'kpi-neutral'}">
                {sharpe:.2f}
            </div>
            <div class="status {'status-good' if sharpe > 1 else 'status-bad'}">
                {'GOOD' if sharpe > 1 else 'FAIR'} RISK-ADJUSTED
            </div>
        </div>
    """


def _render_charts_section(results: BacktestResults) -> str:
    """Render all charts."""
    if not results.trades:
        return '<div class="no-data">⚠️ No trades to display</div>'

    return f"""
        <section class="section">
            <h2 class="section-title">📈 Capital Curve</h2>
            <div class="chart-container">
                <canvas id="capitalCurveChart"></canvas>
            </div>
        </section>

        <section class="section">
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 30px;">
                <div>
                    <h2 class="section-title">📊 P&L Distribution</h2>
                    <div class="chart-container small">
                        <canvas id="pnlDistributionChart"></canvas>
                    </div>
                </div>
                <div>
                    <h2 class="section-title">🎯 Exit Reasons</h2>
                    <div class="chart-container small">
                        <canvas id="exitReasonChart"></canvas>
                    </div>
                </div>
            </div>
        </section>

        <section class="section">
            <h2 class="section-title">📉 Win Rate by Regime</h2>
            <div class="chart-container">
                <canvas id="regimeWinRateChart"></canvas>
            </div>
        </section>

        <section class="section">
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 30px;">
                <div>
                    <h2 class="section-title">💹 Win Rate by IV Percentile</h2>
                    <div class="chart-container small">
                        <canvas id="ivAnalysisChart"></canvas>
                    </div>
                </div>
                <div>
                    <h2 class="section-title">📅 Monthly P&L</h2>
                    <div class="chart-container small">
                        <canvas id="monthlyPnlChart"></canvas>
                    </div>
                </div>
            </div>
        </section>
    """


def _render_stats_section(results: BacktestResults) -> str:
    """Render statistics section."""
    return f"""
        <section class="section">
            <h2 class="section-title">📋 Performance Statistics</h2>
            <div class="stats-row">
                <div class="stat-box">
                    <div class="stat-label">Total Trades</div>
                    <div class="stat-value">{results.total_trades}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Winners / Losers</div>
                    <div class="stat-value">{results.winning_trades}W / {results.losing_trades}L</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Avg Win</div>
                    <div class="stat-value" style="color: #238636;">₹{results.avg_win_rupees:,.0f}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Avg Loss</div>
                    <div class="stat-value" style="color: #da3633;">₹{results.avg_loss_rupees:,.0f}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">W/L Ratio</div>
                    <div class="stat-value">{results.win_loss_ratio:.2f}x</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Avg Trade Duration</div>
                    <div class="stat-value">{results.avg_trade_duration_minutes:.0f} min</div>
                </div>
            </div>
        </section>
    """


def _render_trade_log(results: BacktestResults) -> str:
    """Render last 50 trades in table format."""
    if not results.trades:
        return '<div class="no-data">No trades executed</div>'

    trades_to_show = results.trades[-50:]  # Last 50 trades
    rows = ""

    for trade in trades_to_show:
        row_class = "win" if trade.pnl_rupees > 0 else "loss"
        pnl_class = "pnl-positive" if trade.pnl_rupees > 0 else "pnl-negative"
        regime_class = f"regime-{trade.regime}"

        rows += f"""
            <tr class="{row_class}">
                <td>{trade.entry_time.strftime('%Y-%m-%d %H:%M')}</td>
                <td>{trade.direction}</td>
                <td>{trade.strike}</td>
                <td>₹{trade.entry_premium:.2f}</td>
                <td>₹{trade.exit_premium:.2f if trade.exit_premium else 0:.2f}</td>
                <td class="{pnl_class}">₹{trade.pnl_rupees:+,.0f}</td>
                <td class="{pnl_class}">{trade.pnl_pct:+.1f}%</td>
                <td>{trade.duration_minutes}</td>
                <td><span class="regime-label {regime_class}">R{trade.regime}</span></td>
                <td>{trade.reason_for_exit}</td>
            </tr>
        """

    return f"""
        <section class="section">
            <h2 class="section-title">📑 Trade Log (Last 50)</h2>
            <table>
                <thead>
                    <tr>
                        <th>Entry Time</th>
                        <th>Dir</th>
                        <th>Strike</th>
                        <th>Entry ₹</th>
                        <th>Exit ₹</th>
                        <th>P&L ₹</th>
                        <th>P&L %</th>
                        <th>Duration</th>
                        <th>Regime</th>
                        <th>Exit Reason</th>
                    </tr>
                </thead>
                <tbody>
                    {rows}
                </tbody>
            </table>
        </section>
    """


def _generate_chart_scripts(results: BacktestResults) -> str:
    """Generate Chart.js initialization scripts."""
    charts = []

    # 1. Capital Curve
    capital_labels = [d["date"] for d in results.daily_pnl]
    capital_values = [d["cumulative"] for d in results.daily_pnl]

    capital_chart = f"""
    new Chart(document.getElementById('capitalCurveChart'), {{
        type: 'line',
        data: {{
            labels: {json.dumps(capital_labels)},
            datasets: [{{
                label: 'Capital Curve',
                data: {json.dumps(capital_values)},
                borderColor: '#58a6ff',
                backgroundColor: 'rgba(88, 166, 255, 0.1)',
                tension: 0.4,
                fill: true,
                pointRadius: 3,
                pointBackgroundColor: '#238636',
            }}]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{
                legend: {{
                    labels: {{ color: '#8b949e' }}
                }}
            }},
            scales: {{
                y: {{
                    ticks: {{ color: '#8b949e' }},
                    grid: {{ color: '#30363d' }},
                    title: {{ display: true, text: 'Capital (₹)', color: '#8b949e' }}
                }},
                x: {{
                    ticks: {{ color: '#8b949e' }},
                    grid: {{ color: '#30363d' }}
                }}
            }}
        }}
    }});
    """
    charts.append(capital_chart)

    # 2. P&L Distribution
    pnl_values = [t.pnl_rupees for t in results.trades]
    pnl_buckets = {
        "Loss > ₹500": len([p for p in pnl_values if p < -500]),
        "Loss ₹0-500": len([p for p in pnl_values if -500 <= p < 0]),
        "Profit ₹0-500": len([p for p in pnl_values if 0 <= p < 500]),
        "Profit ₹500+": len([p for p in pnl_values if p >= 500]),
    }

    pnl_chart = f"""
    new Chart(document.getElementById('pnlDistributionChart'), {{
        type: 'bar',
        data: {{
            labels: {json.dumps(list(pnl_buckets.keys()))},
            datasets: [{{
                label: 'Trade Count',
                data: {json.dumps(list(pnl_buckets.values()))},
                backgroundColor: [
                    '#da3633',
                    'rgba(218, 54, 51, 0.6)',
                    'rgba(35, 134, 54, 0.6)',
                    '#238636'
                ]
            }}]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ labels: {{ color: '#8b949e' }} }} }},
            scales: {{
                y: {{
                    ticks: {{ color: '#8b949e' }},
                    grid: {{ color: '#30363d' }}
                }},
                x: {{
                    ticks: {{ color: '#8b949e' }},
                    grid: {{ color: '#30363d' }}
                }}
            }}
        }}
    }});
    """
    charts.append(pnl_chart)

    # 3. Exit Reasons
    exit_reasons = results.trades_by_exit_reason
    exit_chart = f"""
    new Chart(document.getElementById('exitReasonChart'), {{
        type: 'doughnut',
        data: {{
            labels: {json.dumps(list(exit_reasons.keys()))},
            datasets: [{{
                data: {json.dumps(list(exit_reasons.values()))},
                backgroundColor: ['#238636', '#da3633', '#f85149', '#1f6feb']
            }}]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ labels: {{ color: '#8b949e' }} }} }}
        }}
    }});
    """
    charts.append(exit_chart)

    # 4. Win Rate by Regime
    regime_labels = [f"Regime {r}" for r in sorted(results.trades_by_regime.keys())]
    regime_wr = [results.trades_by_regime[r]["win_rate"] for r in sorted(results.trades_by_regime.keys())]

    regime_chart = f"""
    new Chart(document.getElementById('regimeWinRateChart'), {{
        type: 'bar',
        data: {{
            labels: {json.dumps(regime_labels)},
            datasets: [{{
                label: 'Win Rate %',
                data: {json.dumps(regime_wr)},
                backgroundColor: ['#238636', '#1f6feb', '#8b949e', '#f85149', '#d29922']
            }}]
        }},
        options: {{
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{
                legend: {{ labels: {{ color: '#8b949e' }} }}
            }},
            scales: {{
                x: {{
                    ticks: {{ color: '#8b949e' }},
                    grid: {{ color: '#30363d' }}
                }},
                y: {{
                    ticks: {{ color: '#8b949e' }},
                    grid: {{ color: '#30363d' }}
                }}
            }}
        }}
    }});
    """
    charts.append(regime_chart)

    # 5. IV Analysis
    iv_buckets = list(results.iv_analysis.keys())
    iv_wr = [results.iv_analysis[b]["win_rate"] if b in results.iv_analysis else 0 for b in ["0-20", "20-40", "40-60", "60-80", "80-100"]]

    iv_chart = f"""
    new Chart(document.getElementById('ivAnalysisChart'), {{
        type: 'bar',
        data: {{
            labels: {json.dumps(['0-20', '20-40', '40-60', '60-80', '80-100'])},
            datasets: [{{
                label: 'Win Rate %',
                data: {json.dumps(iv_wr)},
                backgroundColor: '#58a6ff'
            }}]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ labels: {{ color: '#8b949e' }} }} }},
            scales: {{
                y: {{
                    ticks: {{ color: '#8b949e' }},
                    grid: {{ color: '#30363d' }}
                }},
                x: {{
                    ticks: {{ color: '#8b949e' }},
                    grid: {{ color: '#30363d' }}
                }}
            }}
        }}
    }});
    """
    charts.append(iv_chart)

    # 6. Monthly P&L
    monthly_data = {}
    for d in results.daily_pnl:
        month = d["date"][:7]  # YYYY-MM
        if month not in monthly_data:
            monthly_data[month] = 0
        monthly_data[month] += d["pnl"]

    monthly_chart = f"""
    new Chart(document.getElementById('monthlyPnlChart'), {{
        type: 'bar',
        data: {{
            labels: {json.dumps(list(monthly_data.keys()))},
            datasets: [{{
                label: 'Monthly P&L',
                data: {json.dumps(list(monthly_data.values()))},
                backgroundColor: function(context) {{
                    return context.raw >= 0 ? '#238636' : '#da3633';
                }}
            }}]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ labels: {{ color: '#8b949e' }} }} }},
            scales: {{
                y: {{
                    ticks: {{ color: '#8b949e' }},
                    grid: {{ color: '#30363d' }}
                }},
                x: {{
                    ticks: {{ color: '#8b949e' }},
                    grid: {{ color: '#30363d' }}
                }}
            }}
        }}
    }});
    """
    charts.append(monthly_chart)

    return "\n".join(charts)
