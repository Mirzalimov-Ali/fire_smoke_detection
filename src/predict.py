def predict(model, image):
    results = model.predict(
        source=image,
        save=True
    )

    return results