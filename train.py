import torch


def train_full_batch(
    model,
    X_train,
    y_train,
    criterion,
    optimizer,
    num_epochs=200,
    print_every=20
):
    """
    Train a model using full-batch gradient descent.

    Returns:
        train_losses: list of average training loss values per epoch
    """
    train_losses = []

    model.train()

    for epoch in range(num_epochs):

        # Forward pass
        predictions = model(X_train)

        # Compute loss
        loss = criterion(predictions, y_train)

        # Clear old gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        # Store only the scalar value
        train_losses.append(loss.item())

        if print_every and (epoch + 1) % print_every == 0:
            print(
                f"Epoch [{epoch + 1}/{num_epochs}], "
                f"Loss: {loss.item():.4f}"
            )

    return train_losses


def train_with_early_stopping(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    num_epochs=30,
    patience=3
):
    """
    Train a classification model using mini-batches,
    validation tracking, and patience-based early stopping.

    Returns:
        train_losses: average training loss per epoch
        val_accuracies: validation accuracy per epoch
        best_val_accuracy: best validation accuracy achieved
    """
    train_losses = []
    val_accuracies = []

    best_val_accuracy = 0.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(num_epochs):

        # -------------------------
        # Training pass
        # -------------------------
        model.train()

        running_loss = 0.0

        for images, labels in train_loader:

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # -------------------------
        # Validation pass
        # -------------------------
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                outputs = model(images)

                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_accuracy = correct / total
        val_accuracies.append(val_accuracy)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {avg_train_loss:.4f} "
            f"Val Accuracy: {val_accuracy * 100:.2f}%"
        )

        # -------------------------
        # Early stopping
        # -------------------------
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            # Clone tensors so this is a true snapshot
            best_state = {
                k: v.clone()
                for k, v in model.state_dict().items()
            }

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print(
                    f"\nEarly stopping triggered after epoch {epoch + 1}"
                )
                break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    print(
        f"\nBest Validation Accuracy: "
        f"{best_val_accuracy * 100:.2f}%"
    )

    return train_losses, val_accuracies, best_val_accuracy