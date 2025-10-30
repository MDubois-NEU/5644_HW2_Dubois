%Hw2_Q2
%generate data:
%# of samples is N
close all 
clear all
N = 1000;
Nval = 10000;
[xTrain,yTrain,xValidate,yValidate] = hw2q2(N, Nval);
%first, define c(x,w) = w0​ + w1​x_1 ​+ w2​x_2​ + w3(​x_1)^2 ​+ w4​*x_1​*x_2
% ​ + w5​(x_2)^2​ + w6*​(x_1)^3​ + w7((​x_1)^2)​x2 ​+ w8(​x_1)*​x_^2​ + w9​(x_2)^3
v_t = 1e-1*randn(1,N);
v_v = 1e-1*randn(1,Nval);
%MLE:
%train:
ord = 3;
%find design matrix:
%psiT is 500x10
psiT = cubeModel(xTrain)';

w_MLE = inv(psiT'*psiT);
r = psiT'*yTrain';
w_MLE = w_MLE*r;

%estimate and calc error on training
y_est = w_MLE'*psiT' + v_t;
%eval sigma at 2:
sq_error = (yTrain - y_est).^2;
MSE = (1/N)*sum(sq_error);
sig_sq = (MSE.^2);
err = '\nThe MSE error for MLE training data is %1.4f\n';
fprintf(err, MSE)

%evaluate with validation:
psi_val = cubeModel(xValidate)';
y_val = w_MLE'*psi_val' + v_v;
sq_error = (yValidate - y_val).^2;
MSE_val = (1/Nval)*sum(sq_error);
err = '\nThe MSE error for MLE validation data is %1.4f\n';
fprintf(err, MSE_val)

%MAP:
Np = 200;
gamma = logspace(-15,15,Np);
lambda = sig_sq./gamma;
%use gamma as hyperparameter
w_MAP = zeros(10,Np);
r = psiT'*yTrain';
for i = 1:Np
    term = psiT'*psiT + (lambda(i))*eye(10);
    b = inv(term);
    w_MAP(:,i) = b*r;
end
%estimate and calc error for training
y_MAP = w_MAP'*psiT' + v_t;
MAPMSE = zeros(1,Np);
for i = 1:Np
    sq_error = (yTrain - y_MAP(i,:)).^2;
    MAPMSE(i) = (1/N)*sum(sq_error);
end

%estimate and calculate error for val:
y_valMAP = w_MAP'*psi_val' + v_v;
MAPMSE_val = zeros(1,Np);
for i = 1:Np
    sq_error = (yValidate - y_valMAP(i,:)).^2;
    MAPMSE_val(i) = (1/Nval)*sum(sq_error);
end

%then MAP MSE is a vector, find minimum and the gamma value:
%for training and validation:
[t_err, t_ind] = min(MAPMSE);
[v_err, v_ind] = min(MAPMSE_val);
% err = '\nThe minimum MSE error for MAP training data is %1.4f\n';
% gam = '\n the optimal gamma value is %1.4f\n';
% fprintf(err, t_err)
% fprintf(gam, gamma(t_ind))
vart = '\nFor Training Data: \nThe sigma^2 value used is: %2.4f \n The optimal lambda value is: %2.4g \n The opt gamma is: %1.4g \n The gamma index is: %d \n the MSE for MAP is: %1.4f \n';
fprintf(vart, sig_sq, lambda(t_ind), gamma(t_ind), t_ind, MAPMSE_val(t_ind))
vars = '\nFor Validation: \nThe sigma^2 value used is: %2.4f \n The optimal lambda value is: %2.4g \n The opt gamma is: %1.4g \n The gamma index is: %d \n the MSE for MAP is: %1.4f \n';
% err = '\nThe minimum MSE error for MAP validation data is %1.4f \n';
% gam = '\n the optimal lambda value is %1.4f\n';
% fprintf(err, v_err)
% fprintf(gam, gamma(v_ind))
fprintf(vars, sig_sq, lambda(v_ind), gamma(v_ind), v_ind, MAPMSE_val(v_ind))

%graph
figure(3)
%plot(gamma, MAPMSE_val)

semilogx(lambda, MAPMSE)
hold on
semilogx(lambda, MAPMSE_val)
semilogx(lambda(v_ind), MAPMSE_val(v_ind), 'or', LineWidth=2)
semilogx(lambda(t_ind), MAPMSE(t_ind), 'ob', LineWidth=2)
legend('Training', 'validation', 'Opt gamma for Validation', 'Opt gamma for Training')
xlabel('Lambda')
ylabel('Mean sq-error')
title('MSE for different values of Lambda')
%semilogx(gamma, MAPMSE)

figure(4)
disp('The actual data set against the predicted Y using ML')
hold on
plot3(xValidate(1,:),xValidate(2,:),yValidate,'.b')
plot3(xValidate(1,:),xValidate(2,:),y_val,'.m'), axis equal,
xlabel('x1'),ylabel('x2'), zlabel('y_est'), title('ML Validation Dataset'),
legend('True Dataset', 'Estimated Dataset')
view(3)

figure(5)
disp('The actual data set against the predicted Y using MAP and optimal gamma')
hold on
plot3(xValidate(1,:),xValidate(2,:),yValidate,'.b')
plot3(xValidate(1,:),xValidate(2,:),y_valMAP(v_ind,:),'.m'), axis equal,
xlabel('x1'),ylabel('x2'), zlabel('y_est'), title('MAP Validation Dataset'),
legend('True Dataset', 'Estimated Dataset')
view(3)


function a = MLmin(theta, x, y)
   term = y - cubeModel(x, theta);
   a = sum(term.^2);
end


function z = cubeModel(x, w)
    %augment and create model: 
    z = [ones(1,length(x));x];
    x1 = x(1,:);
    x2 = x(2,:);
    z = [z; x1.^2; x1.*x2; x2.^2; x1.^3; (x1.^2).*x2;...
        (x2.^2).*x1; x2.^3];  
end

%from crossfitPoly code given
function PsiX = formPsiX(x,M,N);
    % Forms a transposed van der Monde matrix with N values in x up to
    % polynomial power M
    PsiX = zeros(M+1,N); 
    PsiX(1,:) = ones(1,N);
    for m = 1:M 
        PsiX(m+1,:) = x.^m; 
    end
end