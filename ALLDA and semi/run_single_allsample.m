% Running ALLDA and ALLDA_semi on different datasets
% and evaluating their performance using 1-NN classifier.


%% 1. Load data
%data_path = 'D:\0_Work\Data run\Data\arcene.mat';
data_path = 'D:\0_Work\Data run\Data\COIL20.mat', 'COIL20';
%data_path = 'D:\0_Work\Data run\Data\Isolet.mat', 'Isolet';
%data_path = 'D:\0_Work\Data run\Data\MSRA25.mat', 'MSRA25';
%data_path = 'D:\0_Work\Data run\Data\ORL.mat', 'ORL';
%data_path = 'D:\0_Work\Data run\Data\USPS.mat', 'USPS';
%data_path = 'D:\0_Work\Data run\Data\mnist.mat', 'MNIST';

load(data_path);  

X = X';
%fprintf('X size: %d x %d\n', size(X,1), size(X,2));
%fprintf('Y size: %d x %d\n', size(Y,1), size(Y,2));
n_class = length(unique(Y));
n = size(X, 2);
n_run = 20;

acc_allma = zeros(1, n_run);
acc_allma_semi = zeros(1, n_run);

%% Parameters
pca_dim = 98;
reduced_dim = 40;
h1 = 2;
h2 = 10;
r = 2;
alpha = 0.1;
maxiter = 10;

%% 2. PCA
meanX = mean(X,2);
X_centered = X - meanX;
[U, S, ~] = svd(X_centered, 'econ');
eigvals = diag(S).^2;
total_var = sum(eigvals);
cum_var = cumsum(eigvals) / total_var;
k = find(cum_var >= 0.98, 1, 'first'); % number of components for 98% variance
X_pca = U(:, 1:k)' * X_centered;

parfor run = 1:n_run
    fprintf('Run %d/%d...\n', run, n_run);
    
    %% 3. 50/50 train test split
    rng(run);  % for reproducibility seed = numofrun

    train_idx = [];
    test_idx = [];
    for i = 1:n_class
        idx = find(Y == i);
        idx = idx(randperm(length(idx))); % shuffle indices

        n_samples = length(idx);
        n_train = floor(n_samples / 2);
        n_test = n_samples - n_train;

        train_idx = [train_idx, idx(1:n_train)']; % force row vector
        test_idx = [test_idx, idx(n_train+1:end)']; % force row vector
    end

    X_train = X_pca(:, train_idx);
    Y_train = Y(train_idx(:));
    %fprintf('X size: %d x %d\n', size(X_train,1), size(X_train,2));
    %fprintf('Y size: %d x %d\n', size(Y_train,1), size(Y_train,2));
    X_test = X_pca(:, test_idx);
    Y_test = Y(test_idx(:));
    
    %% 4. Run ALLDA
    [~, W_allma, ~] = ALLDA(X_train, Y_train, reduced_dim, h1, r, 1e-5);
    Z_train_allma = W_allma' * X_train;
    Z_test_allma = W_allma' * X_test;
    
    %% 5. Run ALLDA_semi
    [W_semi, ~, ~, ~] = ALLDA_semi(X_train, Y_train, [X_train, X_test], h1, h2, reduced_dim, alpha, maxiter);
    Z_train_semi = W_semi' * X_train;
    Z_test_semi = W_semi' * X_test;
    
    %% 6. Evaluate using 1-NN
    mdl1 = fitcknn(real(Z_train_allma'), Y_train', 'NumNeighbors', 1);
    pred1 = predict(mdl1, real(Z_test_allma'));
    %fprintf('Pred1 size: %d x %d\n', size(pred1,1), size(pred1,2));
    %fprintf('Y size: %d x %d\n', size(Y_test,1), size(Y_test,2));
    acc_allma(run) = sum(pred1 == Y_test) / length(Y_test);
    
    mdl2 = fitcknn(real(Z_train_semi'), Y_train', 'NumNeighbors', 1);
    pred2 = predict(mdl2, real(Z_test_semi'));
    acc_allma_semi(run) = sum(pred2 == Y_test) / length(Y_test);
end

%% Print Results
fprintf('\nALLDA mean acc: %.4f ± %.4f\n', mean(acc_allma), std(acc_allma));
fprintf('ALLDA_semi mean acc: %.4f ± %.4f\n', mean(acc_allma_semi), std(acc_allma_semi));
