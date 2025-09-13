from typing import Dict

from .ml import ModelResult


class BusinessAnalyzer:
    def __init__(self):
        self.metrics: Dict = {}

    def compute(self, model_performance: ModelResult, fleet_size: int = 249) -> Dict:
        # Assumptions (adjust for your economics)
        avg_downtime_cost_per_hour = 50_000
        avg_repair_cost_unplanned = 250_000
        avg_repair_cost_planned   = 100_000
        hours_saved_per_prediction = 48
        implementation_cost = 500_000
        annual_maintenance_budget = 5_000_000

        accuracy_rate = max(0.0, 1 - (model_performance.test_mae / 125.0))
        prevented_failures = fleet_size * accuracy_rate * 0.30
        downtime_savings = prevented_failures * hours_saved_per_prediction * avg_downtime_cost_per_hour
        repair_savings   = prevented_failures * (avg_repair_cost_unplanned - avg_repair_cost_planned)
        total_annual_savings = downtime_savings + repair_savings

        roi = ((total_annual_savings - implementation_cost) / implementation_cost) * 100.0 if implementation_cost else float('inf')
        payback_months = (implementation_cost / total_annual_savings) * 12.0 if total_annual_savings > 0 else float('inf')
        downtime_reduction = (prevented_failures * 48.0) / (fleet_size * 168.0) * 100.0
        maintenance_efficiency = (repair_savings / annual_maintenance_budget) * 100.0

        self.metrics = {
            'accuracy_rate': accuracy_rate,
            'prevented_failures': prevented_failures,
            'downtime_savings': downtime_savings,
            'repair_savings': repair_savings,
            'annual_savings': total_annual_savings,
            'savings_percentage': (total_annual_savings / annual_maintenance_budget) * 100.0,
            'roi': roi,
            'payback_months': payback_months,
            'downtime_reduction': downtime_reduction,
            'maintenance_efficiency': maintenance_efficiency,
            'implementation_cost': implementation_cost
        }
        return self.metrics

    def executive_report(self) -> str:
        m = self.metrics
        report = f"""
╔══════════════════════════════════════════════════════════════╗
║         BUSINESS IMPACT ANALYSIS - EXECUTIVE SUMMARY         ║
╚══════════════════════════════════════════════════════════════╝

FINANCIAL IMPACT
• Annual Cost Savings: ${m['annual_savings']:,.0f}
• Savings Percentage: {m['savings_percentage']:.1f}%
• Return on Investment: {m['roi']:.1f}%
• Payback Period: {m['payback_months']:.1f} months

OPERATIONAL IMPROVEMENTS
• Prevented Failures: {m['prevented_failures']:.0f} / year
• Downtime Reduction: {m['downtime_reduction']:.1f}%
• Maintenance Efficiency: {m['maintenance_efficiency']:.1f}%
• Prediction Accuracy: {m['accuracy_rate']*100:.1f}%

COST BREAKDOWN
• Downtime Savings: ${m['downtime_savings']:,.0f}
• Repair Cost Savings: ${m['repair_savings']:,.0f}
• Implementation Cost: ${m['implementation_cost']:,.0f}

Recommendation: Strong business case. Expected break-even in {m['payback_months']:.0f} months.
"""
        return report
