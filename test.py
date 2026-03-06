import yfinance as yf

def get_stock_data(symbol):

    data = yf.download(symbol, period="5y")

    return data['Close']

data = get_stock_data("MSFT")

print(data.head())