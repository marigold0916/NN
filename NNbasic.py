import numpy as np
import scipy.special

class neuralNetwork:
    def __init__(self, inputnodes, hiddennodes, outputnodes, learningrate):
        self.inodes = inputnodes #입력계층 노드 개수 설정 

        self.hnodes = hiddennodes #은닉계층 노드 개수 설정 

        self.onodes = outputnodes #출력계층 노드 개수 설정 

        self.wih = np.random.normal(0.0, pow(self.hnodes, -0.5), (self.hnodes, self.inodes)) #가중치행렬 배열내 가중치는 w_i_j로 표기, 노드i에서 노드j로 연결됨을 의미
        self.who = np.random.normal(0.0, pow(self.onodes, -0.5), (self.onodes, self.hnodes))

        self.lr = learningrate#학습률
        

        self.activation_function = lambda x: scipy.special.expit(x)#활성화 함수로 시그모이드 사용
        pass
        
        
        

    def train(self, inputs_list, targets_list):#신경망학습
        inputs = np.array(inputs_list, ndmin=2).T 
        targets = np.array(targets_list, ndmin=2).T

        hidden_inputs = np.dot(self.wih, inputs)
        hidden_outputs = self.activation_function(hidden_inputs)

        final_inputs = np.dot(self.who, hidden_outputs)
        final_outputs = self.activation_function(final_inputs) 

        outputs_errors = targets - final_outputs#오차는 실제 값 - 계산 값
        hidden_errors = np.dot(self.who.T, outputs_errors)
        self.who += self.lr*np.dot((outputs_errors * final_outputs * (1.0 - final_outputs)), np.transpose(hidden_outputs))#은닉계측와 출력계층간의 가중치 업데이트
        self.wih += self.lr * np.dot((hidden_errors * hidden_outputs * (1.0 - hidden_outputs)), np.transpose(inputs))
        pass

    def query(self, inputs_list):#신경망에 질의
        inputs = np.array(inputs_list, ndmin = 2).T #입력 리스트를 2차원행렬로 변환
        hidden_inputs = np.dot(self.wih, inputs) #은닉계층에서 나가는 신호 계산
        hidden_outputs = self.activation_function(hidden_inputs) #은닉 계층에서 나가는 신호를 계산

        final_inputs = np.dot(self.who, hidden_outputs) #최종 출력 계층으로 들어오는 신호를 계산
        final_outputs = self.activation_function(final_inputs) #최종 출력 계층에서 나가는 신호를 계산

        return final_outputs
    

input_nodes = 3
hidden_nodes = 3
output_nodes = 3
learning_rate = 0.3
n = neuralNetwork(input_nodes, hidden_nodes, output_nodes, learning_rate)
n.query([1.0, 0.5, -1.5])

