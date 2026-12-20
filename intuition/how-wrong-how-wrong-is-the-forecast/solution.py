def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    err = 0
    for i in range(len(forecast)):
        err += (forecast[i] - actual[i])**2
    return err / len(forecast) * 2
