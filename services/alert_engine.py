def generate_alert(label):
    if label in ["stress", "depression"]:
        return "High-Risk"
    else:
        return "Normal"