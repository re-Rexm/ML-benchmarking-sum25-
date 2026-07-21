% Running SLDR models (LDA, HLDA, MMDA, WHMMDA, PLS-DA, SDA) on a dataset
% and evaluating their performance using 1-NN classifier.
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
%X = X';
Y = Y(:);
n_class = length(unique(Y));
n = size(X, 2);
n_run = 20;
%tabulate(Y)
acc_hlda = zeros(1, n_run);
acc_mmda = zeros(1, n_run);
acc_whmmda = zeros(1, n_run);
acc_sda = zeros(1, n_run);

% Parameters
pca_dim = .98;
dim = n_class-1; 

%data_centered = X - mean(X, 1);
%cov_matrix = data_centered' * data_centered;
%[eVecs, eVals] = eig(cov_matrix, 'vector');
%[eVals_sorted, sort_idx] = sort(eVals, 'descend');
%eVecs_sorted = eVecs(:, sort_idx);
%evals_sum = sum(eVals_sorted);
%normalized_evals = eVals_sorted / evals_sum;
%cumulative_sum = cumsum(normalized_evals);
%m = find(cumulative_sum >= pca_dim, 1);
%projectedData= data_centered * eVecs_sorted(:, 1:m);

%X = projectedData;
parfor run = 1:n_run
    fprintf('Run %d/%d...\n', run, n_run);

    % 3. 50/50 train test split
    rng(run);  % for reproducibility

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
    Y_train = Y(train_idx(:));
    X_test = X(test_idx, :);
    Y_test = Y(test_idx(:));

    % Normalize training set
    X_mean = mean(X_train, 1);
    X_std = std(X_train, 0, 1);
    X_std(X_std == 0) = 1; % avoid division by zero

    X_train_norm = (X_train - X_mean) ./ X_std;
    X_test_norm = (X_test - X_mean) ./ X_std;


    X_train = X_train_norm;
    X_test = X_test_norm;

    % --- HLDA ---
    %[para_hlda, Z_train_hlda] = hlda_sldr(X_train, Y_train, dim);
    %Z_test_hlda = test_sldr(X_test, para_hlda);
    %mdl_hlda = fitcknn(Z_train_hlda, Y_train, 'NumNeighbors', 1);
    %pred_hlda = predict(mdl_hlda, Z_test_hlda);
    %acc_hlda(run) = sum(pred_hlda == Y_test) / length(Y_test);
    
    % --- SDA ---
    %[para_sda, Z_train_sda] = sda_sldr(X_train, Y_train, dim);
    %Z_test_sda = test_sldr(X_test, para_sda);
    %mdl_sda = fitcknn(Z_train_sda, Y_train, 'NumNeighbors', 1);
    %pred_sda = predict(mdl_sda, Z_test_sda);
    %acc_sda(run) = sum(pred_sda == Y_test) / length(Y_test);

    % --- MMDA ---
    %[para_mmda, Z_train_mmda] = mmda_sldr(X_train, Y_train, dim);
    %Z_test_mmda = test_sldr(X_test, para_mmda);
    %mdl_mmda = fitcknn(Z_train_mmda, Y_train, 'NumNeighbors', 1);
    %pred_mmda = predict(mdl_mmda, Z_test_mmda);
    %acc_mmda(run) = sum(pred_mmda == Y_test) / length(Y_test);
    
    % --- WHMMDA ---
    [para_whmmda, Z_train_whmmda] = whmmda_sldr(X_train, Y_train, dim);
    Z_test_whmmda = test_sldr(X_test, para_whmmda);
    mdl_whmmda = fitcknn(Z_train_whmmda, Y_train, 'NumNeighbors', 1);
    pred_whmmda = predict(mdl_whmmda, Z_test_whmmda);
    acc_whmmda(run) = sum(pred_whmmda == Y_test) / length(Y_test);
       
end

elapsedTime = toc;

% Print in terminal
fprintf('\nData: ');
disp(data_path)
fprintf('\nHLDA mean acc: %.4f ± %.4f\n', mean(acc_hlda), std(acc_hlda));
fprintf('MMDA mean acc: %.4f ± %.4f\n', mean(acc_mmda), std(acc_mmda));
fprintf('WHMMDA mean acc: %.4f ± %.4f\n', mean(acc_whmmda), std(acc_whmmda));
fprintf('SDA mean acc: %.4f ± %.4f\n', mean(acc_sda), std(acc_sda));

fprintf('Elapsed time: %.2f seconds\n', elapsedTime);
