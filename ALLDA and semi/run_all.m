% Running ALLDA and ALLDA_semi on different datasets
% and evaluating their performance using 1-NN classifier.

%COIL20 ALLDA mean acc: 0.9465 ± 0.0105
%COIL20 ALLDA_semi mean acc: 0.9615 ± 0.0080

%Isolet ALLDA mean acc: 0.8162 ± 0.0121
%Isolet ALLDA_semi mean acc: 0.8704 ± 0.0109

%MSRA25 ALLDA mean acc: 0.9977 ± 0.0017
%MSRA25 ALLDA_semi mean acc: 0.9978 ± 0.0019

%USPS ALLDA mean acc: 0.9402 ± 0.0040
%USPS ALLDA_semi mean acc: 0.9423 ± 0.0042

%% 1. Load data
datasets = {
    %'D:\0_Work\Data run\Data\arcene.mat', 'Arcene';
    'D:\0_Work\Data run\Data\COIL20.mat', 'COIL20';
    'D:\0_Work\Data run\Data\Isolet.mat', 'Isolet';
    'D:\0_Work\Data run\Data\MSRA25.mat', 'MSRA25';
    %'D:\0_Work\Data run\Data\ORL.mat', 'ORL';
    'D:\0_Work\Data run\Data\USPS.mat', 'USPS';
};

% Loop through each dataset
for i = 1:size(datasets, 1)
    filePath = datasets{i, 1};
    varName = datasets{i, 2};

    % Load the specific variable from the .mat file
    %fprintf('Loading dataset %s...\n', varName);

    load(filePath);  

    X = X';
    %fprintf('X size: %d x %d\n', size(X,1), size(X,2));
    %fprintf('Y size: %d x %d\n', size(Y,1), size(Y,2));
    n_class = length(unique(Y));
    n = size(X, 2);
    n_run = 20;

    acc_allma = zeros(1, n_run);
    acc_allma_semi = zeros(1, n_run);

    %% Parameters
    %% Parameters
    pca_dim = 98;
    reduced_dim = 40;
    h1 = 2; %neighbour between each classes
    h2 = 10; %neighbour within global class
    r =2; %sparsity
    alpha = 0.1; %convergence threshold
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

    for run = 1:n_run
        %fprintf('Run %d/%d...\n', run, n_run);

        %% 3. 50/50 train test split
        rng(run);  % for reproducibility seed = numofrun

        % Find the number of samples in each class
        class_counts = histcounts(Y, n_class);
        min_samples = min(class_counts);  % smallest class size
        %fprintf('Min sample: %d \n', min_samples);

        % Determine how many samples to take from each class for train/test
        train_per_class = floor(min_samples/2);
        test_per_class = min_samples - train_per_class;

        train_idx = [];
        test_idx = [];
        for i = 1:n_class
            idx = find(Y == i);
            idx = idx(randperm(length(idx)));

            n_available = length(idx);
            n_train = min(train_per_class, n_available);
            n_test = min(test_per_class, n_available - n_train);

            % Take the determined number of samples
            train_idx = [train_idx, idx(1:n_train)];
            test_idx = [test_idx, idx(n_train+1:n_train+n_test)];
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
        mdl1 = fitcknn(Z_train_allma', Y_train', 'NumNeighbors', 1);
        pred1 = predict(mdl1, Z_test_allma');
        %fprintf('Pred1 size: %d x %d\n', size(pred1,1), size(pred1,2));
        %fprintf('Y size: %d x %d\n', size(Y_test,1), size(Y_test,2));
        acc_allma(run) = sum(pred1 == Y_test) / length(Y_test);

        mdl2 = fitcknn(Z_train_semi', Y_train', 'NumNeighbors', 1);
        pred2 = predict(mdl2, Z_test_semi');
        acc_allma_semi(run) = sum(pred2 == Y_test) / length(Y_test);
    end

    %% Print Results
    fprintf('\n%s ALLDA mean acc: %.4f ± %.4f\n', varName, mean(acc_allma), std(acc_allma));
    fprintf('%s ALLDA_semi mean acc: %.4f ± %.4f\n\n\n', varName, mean(acc_allma_semi), std(acc_allma_semi));
    acc_allma = 0;
    acc_allma_semi = 0;
end    
