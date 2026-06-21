from uagents import Model

class PropertyMetrics(Model):
    address: str
    price: float
    estimated_rent: float
    monthly_expenses: float

class AnalyzePropertyRequest(Model):
    raw_zillow_data: str