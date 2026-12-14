clear;
close all;
clc;

%% ===== LOAD DATA =====

datasetFile = fullfile('resultsbackups', 'vmf_fixed_K=10_full.mat');

D = load(datasetFile);

%% ===== SUBJECT ALIGNMENT =====

referenceSubjectID = D.subjectIDs(1);

[alignedData, alignment] = ...
    alignVMFComponents(D, referenceSubjectID);

fprintf('Subject alignment completed.\n');

%% ===== PCA ACROSS ALL FREQUENCIES: BEFORE vs AFTER ALIGNMENT =====

analysisEar = 1;   % 1 = left, 2 = right

nFreq = numel(D.frequencies);
nSubjects = numel(D.subjectIDs);

K = D.allModels{1,1,analysisEar}.K;

% Results
pc1Before  = zeros(nFreq,1);
pc12Before = zeros(nFreq,1);
pc15Before = zeros(nFreq,1);
nPC90Before = zeros(nFreq,1);

pc1After  = zeros(nFreq,1);
pc12After = zeros(nFreq,1);
pc15After = zeros(nFreq,1);
nPC90After = zeros(nFreq,1);

fprintf('Running PCA for %d frequency bins...\n', nFreq);

for j = 1:nFreq

    % ===== BUILD FEATURE MATRICES =====

    Xbefore = zeros(nSubjects, 5*K + 1);
    Xafter  = zeros(nSubjects, 5*K + 1);

    for s = 1:nSubjects

        modelBefore = D.allModels{s,j,analysisEar};
        modelAfter  = alignedData.allModels{s,j,analysisEar};

        assert(modelBefore.K == K);
        assert(modelAfter.K == K);

        rowBefore = zeros(1, 5*K + 1);
        rowAfter  = zeros(1, 5*K + 1);

        idx = 1;

        for k = 1:K

            % ===== BEFORE =====

            rowBefore(idx) = modelBefore.pi(k);
            idx = idx + 1;

            rowBefore(idx:idx+2) = modelBefore.mu(k,:);
            idx = idx + 3;

            rowBefore(idx) = log1p(modelBefore.kappa(k));
            idx = idx + 1;

        end

        rowBefore(idx) = log(modelBefore.scale + eps);

        % Reset index
        idx = 1;

        for k = 1:K

            % ===== AFTER =====

            rowAfter(idx) = modelAfter.pi(k);
            idx = idx + 1;

            rowAfter(idx:idx+2) = modelAfter.mu(k,:);
            idx = idx + 3;

            rowAfter(idx) = log1p(modelAfter.kappa(k));
            idx = idx + 1;

        end

        rowAfter(idx) = log(modelAfter.scale + eps);

        Xbefore(s,:) = rowBefore;
        Xafter(s,:)  = rowAfter;

    end


    % ===== REMOVE CONSTANT FEATURES =====

    keepBefore = std(Xbefore,0,1) > 1e-12;
    keepAfter  = std(Xafter,0,1)  > 1e-12;

    Xbefore = Xbefore(:,keepBefore);
    Xafter  = Xafter(:,keepAfter);


    % ===== STANDARDIZE =====

    Xbefore = zscore(Xbefore);
    Xafter  = zscore(Xafter);


    % ===== PCA BEFORE =====

    [~,~,~,~,explainedBefore] = pca(Xbefore);

    pc1Before(j) = explainedBefore(1);

    pc12Before(j) = ...
        sum(explainedBefore(1:min(2,numel(explainedBefore))));

    pc15Before(j) = ...
        sum(explainedBefore(1:min(5,numel(explainedBefore))));

    nPC90Before(j) = ...
        find(cumsum(explainedBefore) >= 90, 1);


    % ===== PCA AFTER =====

    [~,~,~,~,explainedAfter] = pca(Xafter);

    pc1After(j) = explainedAfter(1);

    pc12After(j) = ...
        sum(explainedAfter(1:min(2,numel(explainedAfter))));

    pc15After(j) = ...
        sum(explainedAfter(1:min(5,numel(explainedAfter))));

    nPC90After(j) = ...
        find(cumsum(explainedAfter) >= 90, 1);


    if mod(j,100) == 0
        fprintf('%d / %d frequencies done\n', j, nFreq);
    end

end


% ===== SUMMARY =====

fprintf('\n===== MEAN OVER ALL FREQUENCIES =====\n');

fprintf('PC1:    %.2f %% -> %.2f %%\n', ...
    mean(pc1Before), ...
    mean(pc1After));

fprintf('PC1-2:  %.2f %% -> %.2f %%\n', ...
    mean(pc12Before), ...
    mean(pc12After));

fprintf('PC1-5:  %.2f %% -> %.2f %%\n', ...
    mean(pc15Before), ...
    mean(pc15After));

fprintf('PCs for 90%%: %.2f -> %.2f\n', ...
    mean(nPC90Before), ...
    mean(nPC90After));


% ===== PLOTS =====

figure('Color','w');

t = tiledlayout(2,2, ...
    'TileSpacing','compact');


% ===== PC1 =====

ax1 = nexttile(t);

plot(ax1, D.frequencies, pc1Before, ...
    'DisplayName','Before');

hold(ax1,'on');

plot(ax1, D.frequencies, pc1After, ...
    'DisplayName','After');

grid(ax1,'on');

xlabel(ax1,'Frequency (Hz)');
ylabel(ax1,'Explained variance (%)');

title(ax1,'PC1');

legend(ax1,'Location','best');


% ===== PC1 + PC2 =====

ax2 = nexttile(t);

plot(ax2, D.frequencies, pc12Before, ...
    'DisplayName','Before');

hold(ax2,'on');

plot(ax2, D.frequencies, pc12After, ...
    'DisplayName','After');

grid(ax2,'on');

xlabel(ax2,'Frequency (Hz)');
ylabel(ax2,'Explained variance (%)');

title(ax2,'PC1 + PC2');

legend(ax2,'Location','best');


% ===== PC1-PC5 =====

ax3 = nexttile(t);

plot(ax3, D.frequencies, pc15Before, ...
    'DisplayName','Before');

hold(ax3,'on');

plot(ax3, D.frequencies, pc15After, ...
    'DisplayName','After');

grid(ax3,'on');

xlabel(ax3,'Frequency (Hz)');
ylabel(ax3,'Explained variance (%)');

title(ax3,'PC1-PC5');

legend(ax3,'Location','best');


% ===== NUMBER OF PCs FOR 90% =====

ax4 = nexttile(t);

plot(ax4, D.frequencies, nPC90Before, ...
    'DisplayName','Before');

hold(ax4,'on');

plot(ax4, D.frequencies, nPC90After, ...
    'DisplayName','After');

grid(ax4,'on');

xlabel(ax4,'Frequency (Hz)');
ylabel(ax4,'Number of PCs');

title(ax4,'PCs required for 90% variance');

legend(ax4,'Location','best');

sgtitle(t, sprintf( ...
    'PCA between subjects | Ear %d | Before vs After Alignment', ...
    analysisEar));

%% ===== PCA ACROSS ALL FREQUENCIES: DIRECTIONS ONLY, BEFORE vs AFTER ALIGNMENT =====

analysisEar = 1;   % 1 = left, 2 = right

nFreq = numel(D.frequencies);
nSubjects = numel(D.subjectIDs);

K = D.allModels{1,1,analysisEar}.K;

% Results
pc1BeforeDir   = zeros(nFreq,1);
pc12BeforeDir  = zeros(nFreq,1);
pc15BeforeDir  = zeros(nFreq,1);
nPC90BeforeDir = zeros(nFreq,1);

pc1AfterDir   = zeros(nFreq,1);
pc12AfterDir  = zeros(nFreq,1);
pc15AfterDir  = zeros(nFreq,1);
nPC90AfterDir = zeros(nFreq,1);

fprintf('Running directions-only PCA for %d frequency bins...\n', nFreq);

for j = 1:nFreq

    % ===== BUILD FEATURE MATRICES =====

    XbeforeDir = zeros(nSubjects, 3*K);
    XafterDir  = zeros(nSubjects, 3*K);

    for s = 1:nSubjects

        modelBefore = D.allModels{s,j,analysisEar};
        modelAfter  = alignedData.allModels{s,j,analysisEar};

        assert(modelBefore.K == K);
        assert(modelAfter.K == K);

        % [mu1x mu1y mu1z mu2x mu2y mu2z ... muKz]
        XbeforeDir(s,:) = reshape(modelBefore.mu.', 1, []);
        XafterDir(s,:)  = reshape(modelAfter.mu.', 1, []);

    end


    % ===== REMOVE CONSTANT FEATURES =====

    keepBeforeDir = std(XbeforeDir,0,1) > 1e-12;
    keepAfterDir  = std(XafterDir,0,1)  > 1e-12;

    XbeforeDir = XbeforeDir(:,keepBeforeDir);
    XafterDir  = XafterDir(:,keepAfterDir);


    % ===== PCA BEFORE =====

    [~,~,~,~,explainedBeforeDir] = pca(XbeforeDir);

    pc1BeforeDir(j) = explainedBeforeDir(1);

    pc12BeforeDir(j) = ...
        sum(explainedBeforeDir(1:min(2,numel(explainedBeforeDir))));

    pc15BeforeDir(j) = ...
        sum(explainedBeforeDir(1:min(5,numel(explainedBeforeDir))));

    nPC90BeforeDir(j) = ...
        find(cumsum(explainedBeforeDir) >= 90, 1);


    % ===== PCA AFTER =====

    [~,~,~,~,explainedAfterDir] = pca(XafterDir);

    pc1AfterDir(j) = explainedAfterDir(1);

    pc12AfterDir(j) = ...
        sum(explainedAfterDir(1:min(2,numel(explainedAfterDir))));

    pc15AfterDir(j) = ...
        sum(explainedAfterDir(1:min(5,numel(explainedAfterDir))));

    nPC90AfterDir(j) = ...
        find(cumsum(explainedAfterDir) >= 90, 1);


    if mod(j,100) == 0
        fprintf('%d / %d frequencies done\n', j, nFreq);
    end

end


% ===== SUMMARY =====

fprintf('\n===== DIRECTIONS ONLY: MEAN OVER ALL FREQUENCIES =====\n');

fprintf('PC1:    %.2f %% -> %.2f %%\n', ...
    mean(pc1BeforeDir), ...
    mean(pc1AfterDir));

fprintf('PC1-2:  %.2f %% -> %.2f %%\n', ...
    mean(pc12BeforeDir), ...
    mean(pc12AfterDir));

fprintf('PC1-5:  %.2f %% -> %.2f %%\n', ...
    mean(pc15BeforeDir), ...
    mean(pc15AfterDir));

fprintf('PCs for 90%%: %.2f -> %.2f\n', ...
    mean(nPC90BeforeDir), ...
    mean(nPC90AfterDir));


% ===== PLOTS =====

figure('Color','w');

t = tiledlayout(2,2, ...
    'TileSpacing','compact');


% ===== PC1 =====

ax1 = nexttile(t);

plot(ax1, D.frequencies, pc1BeforeDir, ...
    'DisplayName','Before');

hold(ax1,'on');

plot(ax1, D.frequencies, pc1AfterDir, ...
    'DisplayName','After');

grid(ax1,'on');

xlabel(ax1,'Frequency (Hz)');
ylabel(ax1,'Explained variance (%)');

title(ax1,'PC1');

legend(ax1,'Location','best');


% ===== PC1 + PC2 =====

ax2 = nexttile(t);

plot(ax2, D.frequencies, pc12BeforeDir, ...
    'DisplayName','Before');

hold(ax2,'on');

plot(ax2, D.frequencies, pc12AfterDir, ...
    'DisplayName','After');

grid(ax2,'on');

xlabel(ax2,'Frequency (Hz)');
ylabel(ax2,'Explained variance (%)');

title(ax2,'PC1 + PC2');

legend(ax2,'Location','best');


% ===== PC1-PC5 =====

ax3 = nexttile(t);

plot(ax3, D.frequencies, pc15BeforeDir, ...
    'DisplayName','Before');

hold(ax3,'on');

plot(ax3, D.frequencies, pc15AfterDir, ...
    'DisplayName','After');

grid(ax3,'on');

xlabel(ax3,'Frequency (Hz)');
ylabel(ax3,'Explained variance (%)');

title(ax3,'PC1-PC5');

legend(ax3,'Location','best');


% ===== NUMBER OF PCs FOR 90% =====

ax4 = nexttile(t);

plot(ax4, D.frequencies, nPC90BeforeDir, ...
    'DisplayName','Before');

hold(ax4,'on');

plot(ax4, D.frequencies, nPC90AfterDir, ...
    'DisplayName','After');

grid(ax4,'on');

xlabel(ax4,'Frequency (Hz)');
ylabel(ax4,'Number of PCs');

title(ax4,'PCs required for 90% variance');

legend(ax4,'Location','best');

sgtitle(t, sprintf( ...
    'Directions-only PCA between subjects | Ear %d | Before vs After Alignment', ...
    analysisEar));



%% ===== PCA ONLY vMF DIRECTIONS =====

freqHz = 5000;
analysisEar = 1;

[~, j] = min(abs( ...
    alignedData.frequencies - freqHz));

nSubjects = numel(alignedData.subjectIDs);

K = alignedData.allModels{1,j,analysisEar}.K;

X = zeros(nSubjects, 3*K);

for s = 1:nSubjects

    model = alignedData.allModels{s,j,analysisEar};

    X(s,:) = reshape(model.mu.', 1, []);

end

% ===== PCA =====

[coeff, score, latent, ~, explained] = pca(X);

fprintf('\nPCA directions only AFTER alignment\n');
fprintf('PC1: %.2f %%\n', explained(1));
fprintf('PC2: %.2f %%\n', explained(2));
fprintf('PC1 + PC2: %.2f %%\n', sum(explained(1:2)));
fprintf('PC1-PC5: %.2f %%\n', sum(explained(1:5)));

nPC90 = find(cumsum(explained) >= 90, 1);

fprintf('PCs for 90%%: %d\n', nPC90);

% ===== PLOT =====

figure('Color','w');

scatter( ...
    score(:,1), ...
    score(:,2), ...
    45, ...
    'filled');

grid on;

xlabel(sprintf('PC1 (%.1f%%)', explained(1)));
ylabel(sprintf('PC2 (%.1f%%)', explained(2)));

title(sprintf( ...
    'PCA of vMF directions | %.1f Hz | Ear %d', ...
    alignedData.frequencies(j), analysisEar));

for s = 1:nSubjects
    text( ...
        score(s,1), ...
        score(s,2), ...
        sprintf(' %d', alignedData.subjectIDs(s)), ...
        'FontSize',7);
end


%% ===== PCA SETTINGS 5K + 1 =====

freqHz = 5000;
analysisEar = 1;

[~, j] = min(abs( ...
    alignedData.frequencies - freqHz));

fprintf('Frequency: %.1f Hz\n', ...
    alignedData.frequencies(j));

% ===== BUILD FEATURES =====

nSubjects = numel(alignedData.subjectIDs);

K = alignedData.allModels{1,j,analysisEar}.K;

X = zeros(nSubjects, 5*K + 1);

for s = 1:nSubjects

    model = alignedData.allModels{s,j,analysisEar};

    row = [];
    
    for k = 1:K

        row = [row, ...
            model.pi(k), ...
            model.mu(k,:), ...
            log1p(model.kappa(k))];

    end

    row = [row, log(model.scale + eps)];

    X(s,:) = row;

end

% ===== PCA =====

Xz = zscore(X);

[coeff, score, latent, ~, explained] = pca(Xz);

fprintf('\nPCA AFTER subject alignment\n');
fprintf('PC1: %.2f %%\n', explained(1));
fprintf('PC2: %.2f %%\n', explained(2));
fprintf('PC1 + PC2: %.2f %%\n', sum(explained(1:2)));
fprintf('PC1-PC5: %.2f %%\n', sum(explained(1:5)));

figure('Color','w');

scatter(score(:,1), score(:,2), 40, 'filled');

grid on;

xlabel(sprintf('PC1 %.1f%%', explained(1)));
ylabel(sprintf('PC2 %.1f%%', explained(2)));

title(sprintf( ...
    'PCA between subjects AFTER alignment | %.1f Hz', ...
    alignedData.frequencies(j)));


%% ===== CLASSIFICATION DATASETS =====
% Goal: classify SubjectID from different subsets of vMF parameters

analysisEar = 1;    % 1 = left, 2 = right

nSubjects = numel(alignedData.subjectIDs);
nFreq = numel(alignedData.frequencies);

K = alignedData.allModels{1,1,analysisEar}.K;

% ===== FREQUENCY SUBSAMPLING =====
% Start with every 8th frequency bin to keep Classification Learner fast.

freqStride = 8;
usedFreq = 1:freqStride:nFreq;

% Same train/test frequencies for ALL experiments
% Every 5th selected frequency goes to test set.

testFreq = usedFreq(5:5:end);
trainFreq = setdiff(usedFreq, testFreq);

fprintf('Train frequencies: %d\n', numel(trainFreq));
fprintf('Test frequencies:  %d\n', numel(testFreq));

% ===== FEATURE NAMES =====

muNames = strings(1,3*K);
piNames = strings(1,K);
kappaNames = strings(1,K);

for k = 1:K

    muNames(3*k-2) = sprintf('Mu%d_X',k);
    muNames(3*k-1) = sprintf('Mu%d_Y',k);
    muNames(3*k)   = sprintf('Mu%d_Z',k);

    piNames(k) = sprintf('Pi%d',k);
    kappaNames(k) = sprintf('Kappa%d',k);

end

% ===== BUILD ALL OBSERVATIONS =====

nObs = nSubjects * numel(usedFreq);

Xmu    = zeros(nObs,3*K);
Xpi    = zeros(nObs,K);
Xkappa = zeros(nObs,K);
Xscale = zeros(nObs,1);

SubjectID = zeros(nObs,1);
FrequencyIndex = zeros(nObs,1);

row = 1;

for s = 1:nSubjects

    for j = usedFreq

        model = alignedData.allModels{s,j,analysisEar};

        % directions
        Xmu(row,:) = reshape(model.mu.',1,[]);

        % weights
        Xpi(row,:) = model.pi(:).';

        % concentrations
        Xkappa(row,:) = log1p(model.kappa(:).');

        % global mixture scale
        Xscale(row) = log(model.scale + eps);

        SubjectID(row) = alignedData.subjectIDs(s);
        FrequencyIndex(row) = j;

        row = row + 1;

    end
end

% ===== TRAIN / TEST MASK =====

isTrain = ismember(FrequencyIndex, trainFreq);
isTest  = ismember(FrequencyIndex, testFreq);

Y = categorical(SubjectID);

% ===== 1. MU ONLY =====

T_mu = array2table(Xmu, ...
    'VariableNames', cellstr(muNames));

T_mu.SubjectID = Y;

Train_mu = T_mu(isTrain,:);
Test_mu  = T_mu(isTest,:);


% ===== 2. PI ONLY =====

T_pi = array2table(Xpi, ...
    'VariableNames', cellstr(piNames));

T_pi.SubjectID = Y;

Train_pi = T_pi(isTrain,:);
Test_pi  = T_pi(isTest,:);


% ===== 3. KAPPA ONLY =====

T_kappa = array2table(Xkappa, ...
    'VariableNames', cellstr(kappaNames));

T_kappa.SubjectID = Y;

Train_kappa = T_kappa(isTrain,:);
Test_kappa  = T_kappa(isTest,:);


% ===== 4. PI + KAPPA =====

X_pi_kappa = [Xpi Xkappa];

names_pi_kappa = [piNames kappaNames];

T_pi_kappa = array2table(X_pi_kappa, ...
    'VariableNames', cellstr(names_pi_kappa));

T_pi_kappa.SubjectID = Y;

Train_pi_kappa = T_pi_kappa(isTrain,:);
Test_pi_kappa  = T_pi_kappa(isTest,:);


% ===== 5. MU + PI + KAPPA =====

X_vmf = [Xmu Xpi Xkappa];

names_vmf = [muNames piNames kappaNames];

T_vmf = array2table(X_vmf, ...
    'VariableNames', cellstr(names_vmf));

T_vmf.SubjectID = Y;

Train_vmf = T_vmf(isTrain,:);
Test_vmf  = T_vmf(isTest,:);


% ===== 6. ALL + SCALE =====

X_all = [Xmu Xpi Xkappa Xscale];

names_all = [muNames piNames kappaNames "Scale"];

T_all = array2table(X_all, ...
    'VariableNames', cellstr(names_all));

T_all.SubjectID = Y;

Train_all = T_all(isTrain,:);
Test_all  = T_all(isTest,:);


% ===== SUMMARY =====

fprintf('\n===== CLASSIFICATION DATASETS =====\n');

fprintf('mu:             %d features\n', 3*K);
fprintf('pi:             %d features\n', K);
fprintf('kappa:          %d features\n', K);
fprintf('pi+kappa:       %d features\n', 2*K);
fprintf('mu+pi+kappa:    %d features\n', 5*K);
fprintf('all+scale:      %d features\n', 5*K+1);

fprintf('\nTraining observations: %d\n', sum(isTrain));
fprintf('Test observations:     %d\n', sum(isTest));
%%
% predictors only
Xtest = Test_all(:, 1:end-1);

% true subject labels
Ytrue = Test_all.SubjectID;

% prediction
Ypred = trainedModelBaggedTrees.predictFcn(Xtest);

% accuracy
accuracy = mean(Ypred == Ytrue) * 100;

fprintf('Independent test accuracy: %.2f %%\n', accuracy);

%%
function [alignedData, alignment] = alignVMFComponents(fixedData, referenceSubjectID)

    %align between subjects for each frequency and ear

    alignedData = fixedData;

    allModels = fixedData.allModels;
    subjectIDs = fixedData.subjectIDs;

    refIdx = find(subjectIDs == referenceSubjectID, 1);
    assert(~isempty(refIdx), 'Reference subject not found.');

    [nSubjects, nFreq, nEars] = size(allModels);

    alignment.referenceSubjectID = referenceSubjectID;
    alignment.permutation = cell(nSubjects, nFreq, nEars);

    alignment.meanAngleBefore = zeros(nSubjects, nFreq, nEars);
    alignment.meanAngleAfter  = zeros(nSubjects, nFreq, nEars);

    for j = 1:nFreq
        for e = 1:nEars

            refModel = allModels{refIdx,j,e};
            K = refModel.K;

            for s = 1:nSubjects

                model = allModels{s,j,e};

                assert(model.K == K, ...
                    'K mismatch between subjects at frequency %d, ear %d.', ...
                    j, e);

                if s == refIdx
                    alignment.permutation{s,j,e} = (1:K).';
                    continue;
                end

                % Before alignment

                angleBefore = acosd(max(-1, min(1, ...
                    sum(refModel.mu .* model.mu, 2))));

                alignment.meanAngleBefore(s,j,e) = mean(angleBefore);

                % Cost matrix: angular distance between every pair of mu

                cost = acosd(max(-1, min(1, ...
                    model.mu * refModel.mu.')));

                % Optimal one-to-one assignment
                pairs = matchpairs(cost, 1e6);

                % ord(k) = component in model corresponding to
                % reference component k
                ord = zeros(K,1);
                ord(pairs(:,2)) = pairs(:,1);

                % Reorder model

                model.mu = model.mu(ord,:);
                model.kappa = model.kappa(ord);
                model.pi = model.pi(ord);

                alignedData.allModels{s,j,e} = model;

                alignment.permutation{s,j,e} = ord;

                % After alignment

                angleAfter = acosd(max(-1, min(1, ...
                    sum(refModel.mu .* model.mu, 2))));

                alignment.meanAngleAfter(s,j,e) = mean(angleAfter);

            end
        end
    end
end