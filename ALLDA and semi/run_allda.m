tic;
%ddpath(genpath('/home/w879mxr/Tomojit_Data_run/Data'));

% 1. Load data
data_path = 'D:\0_Work\Data run\Data\Isolet.mat';
%data_path = 'D:\0_Work\Data run\Data\USPS.mat'; %image
%data_path = 'D:\0_Work\Data run\Data\mnist10k.mat'; %Image
%data_path = 'D:\0_Work\Data run\Data\MSRA25.mat'; %Image
%data_path = 'D:\0_Work\Data run\Data\COIL20.mat';  %image
%data_path = 'D:\0_Work\Data run\Data\ORL.mat'; %Image

load(data_path);  
%X = X/255;
fprintf('Data X shape: ');
disp(size(X));

Y = Y(:); % Ensure Y is a column vector
n_class = length(unique(Y));
n_run = 20;

acc_allma = zeros(1, n_run);

% Parameters
pca_dim = .98;
dim = n_class - 1; % Reduced dimension for ALLDA
h = 2;
r = 2;
perr = 0.1;

%data_centered = X - mean(X, 1);
%cov_matrix = data_centered' * data_centered;
%[eVecs, eVals] = eig(cov_matrix, 'vector');
%[eVals_sorted, sort_idx] = sort(eVals, 'descend');
%eVecs_sorted = eVecs(:, sort_idx);
%cumulative_sum = cumsum(eVals_sorted) / sum(eVals_sorted);
%m = find(cumulative_sum >= pca_dim, 1);
%projectedData = data_centered * eVecs_sorted(:, 1:m);

%X = projectedData;

parfor run = 1:n_run
    fprintf('Run %d/%d...\n', run, n_run);
    
    %50/50 Train-Test Split
    rng(run); 
    
    train_idx = [];
    test_idx = [];
    for i = 1:n_class
        idx = find(Y == i);
        idx = idx(randperm(length(idx)));
        n_samples = length(idx);
        n_train = floor(n_samples / 2);
        n_test = n_samples - n_train;
        train_idx = [train_idx; idx(1:n_train)];
        test_idx = [test_idx; idx(n_train+1:end)];
    end
    
    X_train = X(train_idx, :);
    Y_train = Y(train_idx);
    X_test = X(test_idx, :);
    Y_test = Y(test_idx);
    
    % Normalize Data
    X_mean = mean(X_train, 1);
    X_std = std(X_train, 0, 1);
    X_std(X_std == 0) = 1; % Avoid division by zero
    
    % Apply the same transformation to both train and test sets
    X_train_norm = (X_train - X_mean) ./ X_std;
    X_test_norm = (X_test - X_mean) ./ X_std;
    
    % Run ALLDA
    % Note: ALLDA expects features as rows and samples as columns, so we transpose the data.
    [~, W_allma, ~] = ALLDA(X_train_norm', Y_train, dim, h, r, perr);
    
    % Project training and test data into the learned subspace
    Z_train_allma = W_allma' * X_train_norm';
    Z_test_allma = W_allma' * X_test_norm';
    
    % Evaluate using 1-NN
    % Note: fitcknn expects samples as rows, so we transpose the projected data.
    mdl1 = fitcknn(Z_train_allma', Y_train, 'NumNeighbors', 1);
    pred1 = predict(mdl1, Z_test_allma');
    acc_allma(run) = sum(pred1 == Y_test) / length(Y_test);
    
end

elapsedTime = toc;

% 6. Print Results
fprintf('Data: %s\n', data_path);
fprintf('ALLDA mean acc: %.4f ± %.4f\n', mean(acc_allma), std(acc_allma));
fprintf('Elapsed time: %.2f seconds\n', elapsedTime);
