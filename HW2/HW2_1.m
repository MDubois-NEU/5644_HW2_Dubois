%HW_2 q1
close all 
clear all
warning('off','all')
warning
%p(x) = P(L=0)*p(x|L=0) + P(L=1)*p(x|L=1)
%pdf = sum of posterior*conditional

prior_0 = 0.6;
prior_1 = 0.4;

%p(x|L=0) = w(01)(x|m01, C01) + w(02)(x|m02, C02)
%example from examplesGaussianMixturePDF.m, example of usage in examples
%BinaryClassificationLogisticGLM
m01 = [-0.9; -1.1]'; m02 = [0.8; 0.75]';

%p(x|L=1) = w(11)(x|m11, C11) + w(12)(x|m12, C12)
m11 = [-1.1; 0.8]'; m12 = [0.9; -0.75]';

Cij = [0.75 0; 0 1.25];
w = 0.5; %for all wij


gmm.mean = [m01; m02; m11; m12]';
gmm.cov(:,:,1:4) = repmat(Cij, [1 1 4]);
gmm.priors = [w*prior_0 w*prior_0 w*prior_1 w*prior_1];
gmm.component2label = [0,0,1,1];
gmm.numberOfClasses = 2;

%gmm_1 = gmdistribution([m11; m12], Cij, [w w]);
%dt1 = 50 samples
[dt1, labels1] = generateDataFromGMM(50, gmm,0);
%dt2 = 500 samples
[dt2, labels2] = generateDataFromGMM(500, gmm,0);
%dt3 = 5000 samples
[dt3, labels3] = generateDataFromGMM(5000, gmm,0);
%dv
[dv, labelsv] = generateDataFromGMM(10000, gmm,0);

alldata = {dt1, dt2, dt3, dv};
% Convert component labels to class labels for each sample from
% examplesERM.m
labels_t1 = zeros(1,50);
labels_t2 = zeros(1,500);
labels_t3 = zeros(1,5000);
labels_v = zeros(1,10000);
label_cell = {labels1, labels2, labels3, labelsv};
for m = 1:4
    indm = cellfun(@(x) find(x == m), label_cell, 'UniformOutput', false);
    labels_t1(1,indm{1}) = repmat(gmm.component2label(m),1,length(indm{1}));
    labels_t2(1,indm{2}) = repmat(gmm.component2label(m),1,length(indm{2}));
    labels_t3(1,indm{3}) = repmat(gmm.component2label(m),1,length(indm{3}));
    labels_v(1,indm{4}) = repmat(gmm.component2label(m),1,length(indm{4}));
end
NV0 = length(find(labels_v==0)); %# of label 0
NV1 = length(find(labels_v==1)); %# of label 1
labels_cell = {labels_t1, labels_t2, labels_t3, labels_v};
classCondPDF{1} = gmdistribution([m01; m02], gmm.cov(:,:,1:2), [w w]);
classCondPDF{2} = gmdistribution([m11; m12], gmm.cov(:,:,3:4), [w w]);
% for i = 1:4
%     %cycle through each data dist
%     pxgiven(1,:,i) = pdf(classCondPDF{1}, alldata{i}');
%     pxgiven(2,:,i) = pdf(classCondPDF{2}, alldata{i}');
% end
%minimum p_error w 2 classes is MAP rule:
%P(L=d|x) = P(L=0)*p(x|L=0)/p(x)
    %conditional*prior / sum
%use performERMclassificationGMMdata

%plot our original data
figure(1)
%plot our 2 labels
ind_l1 = find(labels_v == 1);
ind_l0 = find(labels_v == 0);
data_1 = dv(:, ind_l1);
data_0 = dv(:, ind_l0);
plot(data_1(1,:), data_1(2,:), '.b')
hold on
plot(data_0(2,:), data_0(1,:), '+m')
title('Two labels in space')
legend('Label = 1', 'Label = 0')
xlabel('X1'); ylabel('X2');

figure(2)
subplot(2,1,1);
plot(data_1(1,:), data_1(2,:), '.b')
title('Label = 1')
xlabel('X1'); ylabel('X2');

subplot(2,1,2); 
plot(data_0(2,:), data_0(1,:), '+m')
title('Label = 0')
xlabel('X1'); ylabel('X2');

classConditionalPDFTotal = gmdistribution(gmm.mean',gmm.cov,gmm.priors);
classPriors = [prior_0; prior_1];
% Evaluate the likelihood of each sample according to the overall data pdf
%px=classPriors'*pxgivenl;
px = pdf(classConditionalPDFTotal,dv')';
%%
%q1 part 1: just using the validate set
%p_error: sweep with discriminant scores:
%using pdf.m (Matlab) and code from performERMClassigicationGMMdata.m

pxgiven(1,:) = pdf(classCondPDF{1}, dv');
pxgiven(2,:) = pdf(classCondPDF{2}, dv');
%classPosteriors = pxgiven.*repmat(classPriors,1,10000)./px;
%for GMM with 2 classes: : p(x|L=1)/p(x|L=0)
discriminantScore = pxgiven(2,:)./pxgiven(1,:);
gamma = sort(discriminantScore);
gamma(1) = gamma(1) - 100;
gamma(end) = gamma(end) + 100;
%use midpoint between each point in gamma 
for i=1:length(gamma)-1 
    midpt(i) = (gamma(i) + gamma(i+1))/2;
end

%go through midpoints, find decision vector and then evaluate probabilities
for i=1:length(midpt) %vary the threshold
    %from expectedRiskMinimiation.m 
    decision = (discriminantScore >= midpt(i)); 
    %true positive
    detect = find(decision == 1 & labels_v == 1);
    prob_truepos(i) = length(detect)/NV1;
    %false positive
    false_pos = find(decision == 1 & labels_v == 0);
    prob_falsepos(i) = length(false_pos)/NV0;
    %true neg
    true_neg = find(decision == 0 & labels_v == 0);
    prob_trueneg(i) = length(true_neg)/NV0;
    %false neg
    false_neg = find(decision == 0 & labels_v == 1);
    prob_falseneg(i) = length(false_neg)/NV1;
end

%plot ROC curve
figure(3)
hold on
plot(prob_falsepos, prob_truepos, '.b');
xlabel('P(False+)'),ylabel('P(True+)'), title('ROC Curve for Gamma increasing to Inf');

%prep contours:
%from ExpectedRiskMinimization.m
horizontalGrid = linspace(floor(min(dv(1,:))),ceil(max(dv(1,:))),101);
verticalGrid = linspace(floor(min(dv(2,:))),ceil(max(dv(2,:))),91);
[h,v] = meshgrid(horizontalGrid,verticalGrid);
discriminantScoreGridValues = pdf(classCondPDF{1}, [h(:), v(:)])./pdf(classCondPDF{2}, [h(:),v(:)]);
minDSGV = min(discriminantScoreGridValues);
maxDSGV = max(discriminantScoreGridValues);
discriminantScoreGrid = reshape(discriminantScoreGridValues,91,101);
c_levels = linspace(0, 10, 15);


%empirical min perror
p_error_a =  prob_falsepos*prior_0;
p_error_b = prob_falseneg*prior_1;
p_error = prob_falsepos*prior_0 + prob_falseneg*prior_1;
min_error_ind = find(p_error == min(p_error));
min_error_gamma = midpt(min_error_ind);
emp_decision = (discriminantScore >= min_error_gamma);
emp_false_pos = find(emp_decision == 1 & labels_v == 0);
emp_falsepos_rate = length(emp_false_pos)/NV0;
emp_detect = find(emp_decision == 1 & labels_v == 1);
emp_truepos_rate = length(emp_detect)/NV1;
figure(3)
hold on
plot(emp_falsepos_rate, emp_truepos_rate, 'or', 'LineWidth',3);

%plot empirical rate of classification
ind00 = find(emp_decision==0 & labels_v==0); 
ind10 = find(emp_decision==1 & labels_v==0); 
ind01 = find(emp_decision==0 & labels_v==1); 
ind11 = find(emp_decision==1 & labels_v==1); 
figure(4), % class 0 circle, class 1 +, correct green, incorrect red
subplot(3,1,1)
plot(dv(1,ind00),dv(2,ind00),'og'); hold on,
plot(dv(1,ind10),dv(2,ind10),'or'); hold on,
plot(dv(1,ind01),dv(2,ind01),'+r'); hold on,
plot(dv(1,ind11),dv(2,ind11),'+g'); hold on,
title('Empirical minimum p_error classification results')
legend('Class 0, correct', 'Class 0, incorrect', 'Class 1, correct', 'Class 0,incorrect')
xlabel('X1'); ylabel('X2');

subplot(3,1,2)
hold on 
plot(dv(1,ind00),dv(2,ind00),'og'); hold on,
plot(dv(1,ind10),dv(2,ind10),'or'); hold on,
contour(horizontalGrid,verticalGrid,discriminantScoreGrid,c_levels); % plot equilevel contours of the discriminant function 
title('Empirical minimum p_error classification results for label 0')
legend('Class 0, correct', 'Class 0, incorrect', 'boundary')
xlabel('X1'); ylabel('X2');

subplot(3,1,3)
hold on
plot(dv(1,ind01),dv(2,ind01),'+r'); hold on,
plot(dv(1,ind11),dv(2,ind11),'+g'); hold on,
contour(horizontalGrid,verticalGrid,discriminantScoreGrid,c_levels); % plot equilevel contours of the discriminant function 
title('Empirical minimum p_error classification results for label 1')
legend('Class 1, correct', 'Class 1, incorrect', 'boundary')
xlabel('X1'); ylabel('X2');


%estimate min perror: Loss = 0 on diag
likelihood = log(prior_0/prior_1);
dec_likelihood = (discriminantScore >= likelihood); 
%est true positive
estdetect = find(dec_likelihood == 1 & labels_v == 1);
est_prob_truepos = length(estdetect)/NV1;
%false positive
est_falsepos = find(dec_likelihood == 1 & labels_v == 0);
est_prob_falsepos = length(est_falsepos)/NV0;
%true neg
est_trueneg = find(dec_likelihood == 0 & labels_v == 0);
est_prob_trueneg= length(est_trueneg)/NV0;
%false neg
est_falseneg = find(dec_likelihood == 0 & labels_v == 1);
est_prob_falseneg = length(est_falseneg)/NV1;
p_error_est = est_prob_falsepos*prior_0 + est_prob_falseneg*prior_1;
figure(3)
hold on
plot(est_prob_falsepos, est_prob_truepos, '^g', 'LineWidth',3);
legend('ROC', 'Estimate', 'Empirical')
%this is probably more equal between false + and false -
%plot classification of estimated

ind00 = find(dec_likelihood==0 & labels_v==0); 
ind10 = find(dec_likelihood==1 & labels_v==0); 
ind01 = find(dec_likelihood==0 & labels_v==1); 
ind11 = find(dec_likelihood==1 & labels_v==1); 
figure(5), % class 0 circle, class 1 +, correct green, incorrect red
subplot(3,1,1)
plot(dv(1,ind00),dv(2,ind00),'og'); hold on,
plot(dv(1,ind10),dv(2,ind10),'or'); hold on,
plot(dv(1,ind01),dv(2,ind01),'+r'); hold on,
plot(dv(1,ind11),dv(2,ind11),'+g'); hold on,
title('Estimated minimum p_error classification results')
legend('Class 0, correct', 'Class 0, incorrect', 'Class 1, correct', 'Class 0,incorrect', 'Boundary')
xlabel('X1'); ylabel('X2');

% contour(horizontalGrid,verticalGrid,discriminantScoreGrid,c_levels, 'ShowText', 'on'); % plot equilevel contours of the discriminant function 
% title('Discriminant score boundary')
% xlabel('X1'); ylabel('X2');

figure(5)
subplot(3,1,2);
hold on 
plot(dv(1,ind00),dv(2,ind00),'og'); hold on,
plot(dv(1,ind10),dv(2,ind10),'or'); hold on,
contour(horizontalGrid,verticalGrid,discriminantScoreGrid,c_levels); % plot equilevel contours of the discriminant function 
title('Estimated minimum p_error classification results for label 0')
legend('Class 0, correct', 'Class 0, incorrect', 'boundary')
xlabel('X1'); ylabel('X2');

hold on
subplot(3,1,3);
plot(dv(1,ind01),dv(2,ind01),'+r'); hold on,
plot(dv(1,ind11),dv(2,ind11),'+g'); hold on,
contour(horizontalGrid,verticalGrid,discriminantScoreGrid,c_levels); % plot equilevel contours of the discriminant function 
title('Estimated minimum p_error classification results for label 1')
legend('Class 1, correct', 'Class 1, incorrect', 'boundary')
xlabel('X1'); ylabel('X2');


comparison = '\nA) Using empirical data, the min probability of error is %1.4f\n';
comp = '\nA) Using the estimate, the min probability of error is %1.4f\n\n';
d_comp = '\n The decision boundary was: %1.3f\n';
d_est = '\n the decision boundary was: %1.3f\n';
fprintf(comparison, p_error(min_error_ind));
fprintf(d_comp, min_error_gamma);
fprintf(comp, p_error_est);
fprintf(d_est, likelihood)

% figure(7)
% plot(m01(1), m01(2), 'xb', m02(1), m02(2), 'xr', m11(1), m11(2), 'xm', m12(1), m12(2), 'xk', 'LineWidth', 5)
% legend('m01', 'm02', 'm11', 'm12')
% xlabel('X1'); ylabel('X2')
%%
%part 2: pass all through this function
%Use minimization of negative log likelihood
%h(x, w) = 1/(1+exp(-w'*[1; x]))

for i = 1:3
    %for each data training set
    len = length(alldata{i});
    fprintf('\nTraining Linear Data Set with %1.0f samples\n', len)
    [theta_opt(:,i), p_error(i)] = trainLinModel(alldata{i}, labels_cell{i});
    info = 'theta optimal for training set [%1.4f, %1.4f, %1.4f] \n';
    fprintf(info, theta_opt(:,i));
    info = 'p_error on training data is %1.4f\n';
    fprintf(info, p_error(i));

    %evaluate:
    val_error = evalLinModel(alldata{4}, labels_cell{4}, theta_opt(:,i),i);
    info = 'p_error on validation for this set is %1.4f\n';
    fprintf(info, val_error);
end


fprintf('\n---------------------------------------------\n')
%%
%part 2b: quadratic: 
%use 7 w terms, for xi, xj, xi^2, xj^2, xi*xj, 1
for i = 1:3
    %for each data training set
    len = length(alldata{i});
    fprintf('\nTraining Quadratic Data Set with %1.0f samples\n', len)
    [theta_qopt(:,i), p_error(i)] = trainQuadModel(alldata{i}, labels_cell{i});
    info = 'theta optimal for training set [%1.4f, %1.4f, %1.4f, %1.4f, %1.4f, %1.4f, %1.4f] \n';
    fprintf(info, theta_qopt(:,i));
    info = 'p_error on training data is %1.4f\n';
    fprintf(info, p_error(i));

    %evaluate:
    val_error = evalQuadModel(alldata{4}, labels_cell{4}, theta_qopt(:,i),i);
    info = 'p_error on validation for this set is %1.4f\n';
    fprintf(info, val_error);
end

%quad functions
function p_error = evalQuadModel(data, labels, theta, i)
    %augment data:
    pts = length(labels);

    %compute posteriors:
    post_1 = quadModel(data, theta);
    post_0 = 1-post_1;

    %make pred to calc p_error
    pred = (post_1 > post_0);
    p_error = nnz(pred~=labels)/pts;

    if i ==3
      %contours: 
    horizontalGrid = linspace(floor(min(data(1,:)))-10,ceil(max(data(1,:)))+10,100);
    verticalGrid = linspace(floor(min(data(2,:)))-10,ceil(max(data(2,:)))+10,100);
    [h,v] = meshgrid(horizontalGrid,verticalGrid);
    grid_x = [h(:),v(:)];
    plots = quadModel(grid_x', theta);
    H_grid = reshape(plots, size(h));
    c_levels = [0.5 0.5];
    %linspace(0, 5, 15);
    % contour(h,v,H_grid,[0.5 0.5], 'LineWidth', 2, 'Color', 'k'); % plot equilevel contours of the discriminant function 
    % title('Discriminant score boundary')
    % xlabel('X1'); ylabel('X2')

    ind00 = find(pred==0 & labels==0); 
    ind10 = find(pred==1 & labels==0); 
    ind01 = find(pred==0 & labels==1); 
    ind11 = find(pred==1 & labels==1); 
    figure(9), % class 0 circle, class 1 +, correct green, incorrect red
    subplot(3,1,1)
    plot(data(1,ind00),data(2,ind00),'og'); hold on,
    plot(data(1,ind10),data(2,ind10),'or'); hold on,
    plot(data(1,ind01),data(2,ind01),'+r'); hold on,
    plot(data(1,ind11),data(2,ind11),'+g'); hold on,
    contour(h,v,H_grid,c_levels, 'LineWidth', 1); % plot contour 
    title('Discriminant score boundary')
    xlabel('X1'); ylabel('X2')
    title('Linear Model and boundary for optimal w')
    legend('True negative', 'False Positive', 'True Positive', 'False negative', 'Decision Boundary')

    subplot(3,1,2)
    plot(data(1,ind00),data(2,ind00),'og'); hold on,
    plot(data(1,ind10),data(2,ind10),'or'); hold on,
    contour(h,v,H_grid,c_levels, 'LineWidth', 1); % plot contour 
    title('Data label 0 score boundary')
    legend('True negative', 'False Positive', 'Decision Boundary')

    subplot(3,1,3)
    plot(data(1,ind01),data(2,ind01),'+r'); hold on,
    plot(data(1,ind11),data(2,ind11),'+g'); hold on,
    contour(h,v,H_grid,c_levels, 'LineWidth', 1); % plot contour 
    title('Data label 1 score boundary')
    legend('True Positive', 'False Positive', 'Decision Boundary')
    end
end

function [theta_opt, p_error] = trainQuadModel(data, labels)
    pts = length(labels);
    theta_init = randn(7,1); %initial weight est
    %eq: use fminsearch
    options = optimset('MaxFunEvals',1e4);
    theta_opt = fminsearch(@(theta)NLL_quad(theta, data, labels), theta_init, options);

    %compute posteriors:
    post_1 = quadModel(data, theta_opt);
    post_0 = 1-post_1;
    
    %make pred to calc p_error
    pred = (post_1 > post_0);
    p_error = nnz(pred~=labels)/pts;

    
end

function x = NLL_quad(theta, data, label)
    mod = quadModel(data, theta);
    %clip: to avoid log(0): replace all below 
    mod = max(min(mod, 1-(1e-15)), 1e-15);
    x = -sum(label.*log(mod) + (1-label).*log(1-mod));
end

function h = quadModel(x, w)
    %augment and create model: from logisticGeneralizedLinearModel.m
    n=size(x,1);
    z = [ones(1,length(x));x];
        for r = 1:n
            for c = 1:n
                z = [z;x(r,:).*x(c,:)];
            end
        end    
    h = 1./(1+exp(-w'*z)); % logistic function (sigmoid type nonlinearity)
end

%linear functions
function p_error = evalLinModel(data, labels, theta, i)
    %augment data:
    pts = length(labels);
    data_aug = [data; ones(1,pts)];

    %compute posteriors:
    wb = theta'*data_aug;
    post_1 = 1./(1+exp(wb));
    post_0 = 1-post_1;

    %make pred to calc p_error
    pred = (post_1 > post_0);
    p_error = nnz(pred~=labels)/pts;

    if i ==3
    %contours: 
    horizontalGrid = linspace(floor(min(data_aug(1,:)))-10,ceil(max(data_aug(1,:)))+10,100);
    verticalGrid = linspace(floor(min(data_aug(2,:)))-10,ceil(max(data_aug(2,:)))+10,100);
    [h,v] = meshgrid(horizontalGrid,verticalGrid);
    grid_x = [h(:),v(:)];
    grid_x = [grid_x, ones(size(grid_x, 1), 1)];
    z = theta'*grid_x';
    plots = 1./(1+exp(z));
    c_levels = [0.5 0.5];
    %linspace(0, 5, 15);
    H_grid = reshape(plots, size(h));
    % contour(h,v,H_grid,[0.5 0.5], 'LineWidth', 2, 'Color', 'k'); % plot equilevel contours of the discriminant function 
    % title('Discriminant score boundary')
    % xlabel('X1'); ylabel('X2')

    ind00 = find(pred==0 & labels==0); 
    ind10 = find(pred==1 & labels==0); 
    ind01 = find(pred==0 & labels==1); 
    ind11 = find(pred==1 & labels==1); 
    figure(8), % class 0 circle, class 1 +, correct green, incorrect red
    subplot(3,1,1)
    plot(data(1,ind00),data(2,ind00),'og'); hold on,
    plot(data(1,ind10),data(2,ind10),'or'); hold on,
    plot(data(1,ind01),data(2,ind01),'+r'); hold on,
    plot(data(1,ind11),data(2,ind11),'+g'); hold on,
    contour(h,v,H_grid,c_levels, 'LineWidth', 1); % plot contour 
    title('Discriminant score boundary')
    xlabel('X1'); ylabel('X2')
    title('Linear Model and boundary for optimal w')
    legend('True negative', 'False Positive', 'True Positive', 'False negative', 'Decision Boundary')

    subplot(3,1,2)
    plot(data(1,ind00),data(2,ind00),'og'); hold on,
    plot(data(1,ind10),data(2,ind10),'or'); hold on,
    contour(h,v,H_grid,c_levels, 'LineWidth', 1); % plot contour 
    title('Data label 0 score boundary')
    legend('True negative', 'False Positive', 'Decision Boundary')

    subplot(3,1,3)
    plot(data(1,ind01),data(2,ind01),'+r'); hold on,
    plot(data(1,ind11),data(2,ind11),'+g'); hold on,
    contour(h,v,H_grid,c_levels, 'LineWidth', 1); % plot contour 
    title('Data label 1 score boundary')
    legend('True Positive', 'False Positive', 'Decision Boundary')
    hold off
    end
end

function [theta_opt, p_error] = trainLinModel(data, labels)
    pts = length(labels);
    data_aug = [data; ones(1,pts)];
    theta_init = randn(3,1); %initial weight est
    %eq: use fminsearch
    options = optimset('MaxFunEvals',1e4);
    theta_opt = fminsearch(@(theta)NLL(theta, data_aug, labels), theta_init, options);

    %compute posteriors:
    wb = theta_opt'*data_aug;
    post_1 = 1./(1+exp(wb));
    post_0 = 1-post_1;
    
    %make pred to calc p_error
    pred = (post_1 > post_0);
    p_error = nnz(pred~=labels)/pts;

    
end

function x = NLL(theta, data, label)
    
    wb = theta'*data;
    mod = 1./(1+exp(wb));
    %clip: to avoid log(0): replace all below 
    mod = max(min(mod, 1-(1e-15)), 1e-15);
    x = -sum(label.*log(mod) + (1-label).*log(1-mod));

end