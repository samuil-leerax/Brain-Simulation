import torch
import torch.nn as nn

print(torch.cuda.is_available())   # Should be True
print(torch.cuda.get_device_name(0))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SimpleNeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNeuralNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x
    
input_size = 2
hidden_size = 10
output_size = 1

model = SimpleNeuralNetwork(input_size, hidden_size, output_size)
model = model.to(device)
# Загрузка сохраненной модели
model.load_state_dict(torch.load('simple_nn.pth'))
# Включение режима оценки
model.eval()

# Тестирование модели на новых данных
test_data = torch.tensor([
    [1, 1],
    [5, 5],
    [8, 8],
    [15, 15]
], dtype=torch.float32).to(device)

# Выключение градиентов, для тестирования
with torch.no_grad():
    # Получение предсказаний
    predictions = model(test_data)

# Вывод результатов, многие штуки не обязательны, просто для наглядности
print("test of model: \n")
for i, (input_val, pred) in enumerate(zip(test_data, predictions)):
    print(f"Input: {input_val.cpu().numpy()}, Predicted Output: {pred.item():.4f}")