%% ===== 0. SETTINGS & LOAD DATA (RUN ONCE) =====
% Run this section first, then run sections 1, 2 and/or 3 independently.
% Required existing functions: real_sh_matrix, SOFAload.
% Sections 2 and 3 use saved predictions; they DO NOT retrain the MLP.

clear; close all; clc;

%%

cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.dataDir = fullfile(fileparts(cfg.rootDir), 'HUTUBS', 'HRIRs');
cfg.vmfFile = fullfile(cfg.rootDir, 'resultsbackups', 'vmf_fixed_K=1_full.mat');
cfg.shFile  = fullfile(cfg.rootDir, 'resultsbackups', 'sh_magnitude_L16_full.mat');

% Separate folder: old, potentially inconsistent folds are never reused.
cfg.outDir = fullfile(cfg.rootDir, 'results', 'vmf_to_sh_mlp_cv6_clean');
cfg.freqRange = [2000 10000];
cfg.nFolds = 6;
cfg.nValidation = 10;
cfg.seed = 42;
cfg.foldsToTrain = 1:6;       % Use 6 for a single-fold trial.
cfg.foldsToCompare = 1:6;     % Use 6 if only fold 6 was trained.

cfg.hiddenWidth = 128;
cfg.maxEpochs = 40;
cfg.batchSize = 512;
cfg.learnRate = 1e-3;
cfg.weightDecay = 1e-4;

cfg.vizSubjectID = 3;         % Automatically finds this subject's test fold.
cfg.vizFreqHz = 5000;
cfg.vizEar = 1;               % 1 = left, 2 = right.

if ~isfolder(cfg.outDir), mkdir(cfg.outDir); end

% Read the two input datasets only once.
V = load(cfg.vmfFile, 'allModels', 'subjectIDs', 'frequencies', ...
    'freqBins', 'Nfft', 'L', 'dirs');
S = load(cfg.shFile, 'shCoeffs', 'subjectIDs', 'frequencies', ...
    'freqBins', 'Nfft', 'L');

assert(isequal(V.freqBins(:), S.freqBins(:)), 'vMF/SH frequency bins differ.');
assert(V.Nfft == S.Nfft && V.L == S.L, 'vMF/SH settings differ.');
assert(max(abs(V.frequencies(:) - S.frequencies(:))) < 1e-5, ...
    'vMF/SH frequency values differ.');

[matched, shOrder] = ismember(V.subjectIDs(:), S.subjectIDs(:));
assert(all(matched), 'Some vMF subjects are missing from the SH dataset.');
assert(numel(unique(V.subjectIDs)) == numel(V.subjectIDs), ...
    'Duplicate subject IDs.');

D.subjectIDs = V.subjectIDs(:);
D.nSubjects = numel(D.subjectIDs);
D.freqIdx = find(V.frequencies >= cfg.freqRange(1) & ...
                 V.frequencies <= cfg.freqRange(2));
D.freqHz = double(V.frequencies(D.freqIdx));
D.freqBins = V.freqBins(D.freqIdx);
D.nFreq = numel(D.freqIdx);
D.nEars = 2;
D.Nfft = V.Nfft;
D.L = V.L;
D.nSH = (D.L+1)^2;
D.nFeatures = 7;
D.dirs = double(V.dirs);
D.allModels = V.allModels;
D.Y4 = single(S.shCoeffs(shOrder,D.freqIdx,:,:));

assert(~isempty(D.freqIdx), 'No frequency bins in the selected range.');
assert(isequal(size(D.Y4), [D.nSubjects D.nFreq D.nEars D.nSH]), ...
    'Unexpected SH array dimensions.');
assert(isequal(size(D.allModels,1), D.nSubjects), ...
    'Unexpected vMF subject count.');

[az, el, ~] = cart2sph(D.dirs(:,1), D.dirs(:,2), D.dirs(:,3));
D.Ygrid = real_sh_matrix(D.L, az, el);
D.X4 = zeros(D.nSubjects,D.nFreq,D.nEars,D.nFeatures,'single');

for s = 1:D.nSubjects
    for j = 1:D.nFreq
        for e = 1:D.nEars
            m = D.allModels{s,D.freqIdx(j),e};
            assert(m.K == 1, 'Expected K=1 for every input.');
            features = [double(m.mu(:).'), log1p(double(m.kappa)), ...
                log1p(double(m.scale)), D.freqHz(j)/1000, e-1];
            D.X4(s,j,e,:) = reshape(single(features),1,1,1,D.nFeatures);
        end
    end
end

assert(all(isfinite(D.X4(:))) && all(isfinite(D.Y4(:))), ...
    'Non-finite values in the input or target dataset.');
clear V S matched shOrder az el s j e m features

% Define the CV splits ONCE and use exactly the same splits in every section.
cv.subjectIDs = D.subjectIDs;
cv.freqBins = D.freqBins(:);
cv.freqHz = D.freqHz(:);
cv.freqRange = cfg.freqRange;
cv.Nfft = D.Nfft;
cv.L = D.L;
cv.vmfFile = cfg.vmfFile;
cv.shFile = cfg.shFile;
cv.nFolds = cfg.nFolds;
cv.seed = cfg.seed;
cv.modelSettings = [cfg.hiddenWidth cfg.maxEpochs cfg.batchSize ...
    cfg.learnRate cfg.weightDecay cfg.nValidation];
cv.foldID = zeros(D.nSubjects,1);
cv.trainIdx = cell(cfg.nFolds,1);
cv.valIdx = cell(cfg.nFolds,1);
cv.testIdx = cell(cfg.nFolds,1);

rng(cfg.seed);
perm = randperm(D.nSubjects);
cv.foldID(perm) = mod(0:D.nSubjects-1,cfg.nFolds)+1;
for k = 1:cfg.nFolds
    cv.testIdx{k} = find(cv.foldID==k);
    remaining = find(cv.foldID~=k);
    rng(cfg.seed + 10*k);
    remaining = remaining(randperm(numel(remaining)));
    cv.valIdx{k} = sort(remaining(1:cfg.nValidation));
    cv.trainIdx{k} = setdiff(remaining,cv.valIdx{k});
end
clear perm remaining k

fprintf('Loaded: %d subjects, %d frequencies, %d ears, %d SH coefficients.\n', ...
    D.nSubjects,D.nFreq,D.nEars,D.nSH);
fprintf('Run the TRAIN, COMPARISON or VISUALIZATION section next.\n');

%% ===== 1. TRAIN MLP (RUN INDEPENDENTLY AFTER SECTION 0) =====

manifestFile = fullfile(cfg.outDir, 'cv_manifest.mat');
if isfile(manifestFile)
    old = load(manifestFile,'cv');
    assert(isequaln(old.cv,cv), ...
        'Existing results use a different split/settings. Choose a new outDir.');
else
    assert(isempty(dir(fullfile(cfg.outDir,'fold_*.mat'))), ...
        'Fold files exist without a manifest. Choose a new outDir.');
    save(manifestFile,'cv','-v7.3');
end
clear old

for fold = cfg.foldsToTrain
    fprintf('\n===== TRAINING FOLD %d/%d =====\n',fold,cfg.nFolds);
    trainIdx = cv.trainIdx{fold};
    valIdx = cv.valIdx{fold};
    testIdx = cv.testIdx{fold};

    Xtrain = reshape(D.X4(trainIdx,:,:,:),[],D.nFeatures);
    Ytrain = reshape(D.Y4(trainIdx,:,:,:),[],D.nSH);
    Xval = reshape(D.X4(valIdx,:,:,:),[],D.nFeatures);
    Yval = reshape(D.Y4(valIdx,:,:,:),[],D.nSH);
    Xtest = reshape(D.X4(testIdx,:,:,:),[],D.nFeatures);

    % Normalize using training subjects ONLY.
    meanX = mean(Xtrain,1);
    stdX = max(std(Xtrain,0,1),1e-6);
    meanY = mean(Ytrain,1);
    stdY = std(Ytrain,0,1);
    stdY = max(stdY,max(max(stdY)*1e-3,1e-7));

    Xtrain = (Xtrain-meanX)./stdX;
    Xval = (Xval-meanX)./stdX;
    Xtest = (Xtest-meanX)./stdX;
    Ytrain = (Ytrain-meanY)./stdY;
    Yval = (Yval-meanY)./stdY;

    layers = [
        featureInputLayer(D.nFeatures,'Normalization','none')
        fullyConnectedLayer(cfg.hiddenWidth)
        reluLayer
        fullyConnectedLayer(cfg.hiddenWidth)
        reluLayer
        fullyConnectedLayer(D.nSH)
        regressionLayer
    ];

    options = trainingOptions('adam', ...
        'MaxEpochs',cfg.maxEpochs, ...
        'MiniBatchSize',cfg.batchSize, ...
        'InitialLearnRate',cfg.learnRate, ...
        'L2Regularization',cfg.weightDecay, ...
        'Shuffle','every-epoch', ...
        'ValidationData',{Xval,Yval}, ...
        'ValidationFrequency',max(1,floor(size(Xtrain,1)/cfg.batchSize)), ...
        'ValidationPatience',6, ...
        'Verbose',false, ...
        'Plots','training-progress');

    rng(cfg.seed+1000+fold);  % Same initialization if this fold is rerun.
    net = trainNetwork(Xtrain,Ytrain,layers,options);
    YpredN = predict(net,Xtest,'MiniBatchSize',1024);
    Ypred = single(YpredN.*stdY+meanY);

    % Save the precise test subjects and the training-set mean baseline.
    foldResult.fold = fold;
    foldResult.trainIDs = D.subjectIDs(trainIdx);
    foldResult.valIDs = D.subjectIDs(valIdx);
    foldResult.testIDs = D.subjectIDs(testIdx);
    foldResult.freqHz = D.freqHz(:);
    foldResult.predictedSH = reshape(Ypred, ...
        numel(testIdx),D.nFreq,D.nEars,D.nSH);
    foldResult.meanSH = mean(D.Y4(trainIdx,:,:,:),1);
    foldResult.net = net;
    foldResult.meanX = meanX;
    foldResult.stdX = stdX;
    foldResult.meanY = meanY;
    foldResult.stdY = stdY;

    save(fullfile(cfg.outDir,sprintf('fold_%d.mat',fold)), ...
        'foldResult','-v7.3');
    fprintf('Fold %d saved (%d train / %d val / %d test subjects).\n', ...
        fold,numel(trainIdx),numel(valIdx),numel(testIdx));
    clear foldResult net layers options YpredN Ypred Xtrain Ytrain Xval Yval Xtest
end

%% ===== 2. COMPARE ALL TEST SUBJECTS (RUN INDEPENDENTLY AFTER SECTION 0) =====
% One numeric comparison and one RMSE-vs-frequency plot.
% Reference = original SOFA -> complex SH interpolation -> magnitude,
% exactly as in the vMF fitting script (NOT an SH-target approximation).

manifestFile = fullfile(cfg.outDir,'cv_manifest.mat');
assert(isfile(manifestFile),'Train a fold first: CV manifest not found.');
old = load(manifestFile,'cv');
assert(isequaln(old.cv,cv),'Loaded dataset or CV settings changed.');
clear old

sse = zeros(D.nFreq,3);  % vMF K=1 / MLP / mean HRTF
nMaps = 0;
tested = false(D.nSubjects,1);

for fold = cfg.foldsToCompare
    foldFile = fullfile(cfg.outDir,sprintf('fold_%d.mat',fold));
    assert(isfile(foldFile),'Missing fold_%d.mat; train that fold first.',fold);
    tmp = load(foldFile,'foldResult');
    F = tmp.foldResult;
    clear tmp

    testIdx = cv.testIdx{fold};
    assert(F.fold == fold && ...
        isequal(F.testIDs(:),D.subjectIDs(testIdx)) && ...
        isequal(F.trainIDs(:),D.subjectIDs(cv.trainIdx{fold})) && ...
        isequal(F.valIDs(:),D.subjectIDs(cv.valIdx{fold})), ...
        'Fold %d is not from the current CV split.',fold);
    assert(numel(F.freqHz)==D.nFreq && ...
        max(abs(double(F.freqHz(:))-D.freqHz(:)))<1e-5, ...
        'Fold %d frequency grid does not match.',fold);
    assert(~any(tested(testIdx)),'Repeated test subjects in saved folds.');
    tested(testIdx) = true;

    for t = 1:numel(testIdx)
        s = testIdx(t);
        sofa = SOFAload(fullfile(cfg.dataDir, ...
            sprintf('pp%d_HRIRs_measured.sofa',D.subjectIDs(s))));
        Ymeasured = real_sh_matrix(D.L, ...
            deg2rad(sofa.SourcePosition(:,1)), ...
            deg2rad(sofa.SourcePosition(:,2)));

        for ear = 1:D.nEars
            h = squeeze(sofa.Data.IR(:,ear,:));
            H = fft(h,D.Nfft,2);
            coeff = Ymeasured\H(:,D.freqBins);
            Mtrue = abs(D.Ygrid*coeff);

            % Predicted magnitude and training-set mean magnitude.
            predSH = reshape(F.predictedSH(t,:,ear,:),D.nFreq,D.nSH);
            meanSH = reshape(F.meanSH(1,:,ear,:),D.nFreq,D.nSH);
            Mmlp = D.Ygrid*double(predSH).';
            Mmean = D.Ygrid*double(meanSH).';

            % Reconstruct all K=1 models for this subject and ear at once.
            mu = zeros(3,D.nFreq);
            kappa = zeros(1,D.nFreq);
            scale = zeros(1,D.nFreq);
            for j = 1:D.nFreq
                m = D.allModels{s,D.freqIdx(j),ear};
                mu(:,j) = double(m.mu(:));
                kappa(j) = double(m.kappa);
                scale(j) = double(m.scale);
            end
            logP = (D.dirs*mu).*kappa;
            logP = logP-max(logP,[],1);
            pdf = exp(logP);
            Mvmf = (pdf./sum(pdf,1)).*scale;

            sse(:,1) = sse(:,1)+mean((Mvmf-Mtrue).^2,1).';
            sse(:,2) = sse(:,2)+mean((Mmlp-Mtrue).^2,1).';
            sse(:,3) = sse(:,3)+mean((Mmean-Mtrue).^2,1).';
            nMaps = nMaps+1;
        end
    end
    fprintf('Evaluated fold %d (%d test subjects).\n',fold,numel(testIdx));
    clear F
end

comparison.methods = {'vMF K=1','MLP','Mean HRTF'};
comparison.freqHz = D.freqHz(:);
comparison.rmseByFreq = sqrt(sse/nMaps);
comparison.overallRMSE = sqrt(sum(sse,1)/(nMaps*D.nFreq));
comparison.nSubjects = nnz(tested);
comparison.folds = cfg.foldsToCompare;

fprintf('\nSubjects evaluated: %d / %d\n',comparison.nSubjects,D.nSubjects);
fprintf('vMF K=1 spatial RMSE:   %.4f\n',comparison.overallRMSE(1));
fprintf('MLP spatial RMSE:       %.4f\n',comparison.overallRMSE(2));
fprintf('Mean HRTF spatial RMSE: %.4f\n',comparison.overallRMSE(3));
fprintf('MLP improvement vs K=1: %.1f%%\n', ...
    100*(1-comparison.overallRMSE(2)/comparison.overallRMSE(1)));

figure('Color','w');
plot(comparison.freqHz,comparison.rmseByFreq(:,1), ...
    'LineWidth',1.5,'DisplayName','vMF K=1');
hold on;
plot(comparison.freqHz,comparison.rmseByFreq(:,2), ...
    'LineWidth',1.5,'DisplayName','MLP');
grid on;
xlabel('Frequency (Hz)');
ylabel('Spatial RMSE (linear magnitude)');
title(sprintf('Test reconstruction error (%d subjects)',comparison.nSubjects));
legend('Location','best');
xlim(cfg.freqRange);

save(fullfile(cfg.outDir,'comparison.mat'),'comparison');

%% ===== 3. VISUALIZE ONE TEST CASE (RUN INDEPENDENTLY AFTER SECTION 0) =====
% A test subject is assigned to exactly one fold by the saved CV plan.

manifestFile = fullfile(cfg.outDir,'cv_manifest.mat');
assert(isfile(manifestFile),'Train a fold first: CV manifest not found.');
old = load(manifestFile,'cv');
assert(isequaln(old.cv,cv),'Loaded dataset or CV settings changed.');
clear old

s = find(D.subjectIDs==cfg.vizSubjectID,1);
assert(~isempty(s),'Visualization subject not found.');
fold = cv.foldID(s);
foldFile = fullfile(cfg.outDir,sprintf('fold_%d.mat',fold));
assert(isfile(foldFile), ...
    'Subject %d belongs to fold %d; train that fold first.', ...
    cfg.vizSubjectID,fold);
tmp = load(foldFile,'foldResult');
F = tmp.foldResult;
clear tmp

assert(F.fold==fold && ...
    isequal(F.testIDs(:),D.subjectIDs(cv.testIdx{fold})) && ...
    isequal(F.trainIDs(:),D.subjectIDs(cv.trainIdx{fold})), ...
    'Saved predictions are from a different CV split.');
assert(numel(F.freqHz)==D.nFreq && ...
    max(abs(double(F.freqHz(:))-D.freqHz(:)))<1e-5, ...
    'Saved prediction frequency grid does not match.');

t = find(F.testIDs==cfg.vizSubjectID,1);
[~,j] = min(abs(D.freqHz-cfg.vizFreqHz));
ear = cfg.vizEar;
assert(ismember(ear,1:D.nEars),'Invalid ear index.');

% Original: the same SOFA -> FFT -> SH -> magnitude used in vMF fitting.
sofa = SOFAload(fullfile(cfg.dataDir, ...
    sprintf('pp%d_HRIRs_measured.sofa',cfg.vizSubjectID)));
Ymeasured = real_sh_matrix(D.L, ...
    deg2rad(sofa.SourcePosition(:,1)), ...
    deg2rad(sofa.SourcePosition(:,2)));
h = squeeze(sofa.Data.IR(:,ear,:));
H = fft(h,D.Nfft,2);
coeffOriginal = Ymeasured\H(:,D.freqBins(j));
Moriginal = abs(D.Ygrid*coeffOriginal);

% K=1 vMF reconstruction (same grid normalization as the fitting code).
m = D.allModels{s,D.freqIdx(j),ear};
assert(m.K==1,'Expected K=1 model.');
logP = double(m.kappa)*(D.dirs*double(m.mu(:)));
pdf = exp(logP-max(logP));
Mvmf = double(m.scale)*pdf/sum(pdf);

% SH coefficients in fold results are already denormalized.
coeffMLP = reshape(F.predictedSH(t,j,ear,:),D.nSH,1);
Mmlp = D.Ygrid*double(coeffMLP);

Evmf = abs(Moriginal-Mvmf);
Emlp = abs(Moriginal-Mmlp);
rmseVMFmap = sqrt(mean((Moriginal-Mvmf).^2));
rmseMLPmap = sqrt(mean((Moriginal-Mmlp).^2));

maps = {Moriginal,Mvmf,Mmlp,Evmf,Emlp};
mapTitles = {'Original HRTF','K=1 vMF','MLP prediction', ...
    '|Original - vMF|','|Original - MLP|'};
mapLimits = [min([Moriginal;Mvmf;Mmlp]),max([Moriginal;Mvmf;Mmlp])];
errorLimits = [0,max([Evmf;Emlp])];
tri = convhull(D.dirs);

fig = figure('Color','w','Position',[100 100 1500 850]);
tl = tiledlayout(fig,2,3,'TileSpacing','compact');
for p = 1:5
    ax = nexttile(tl);
    trisurf(tri,D.dirs(:,1),D.dirs(:,2),D.dirs(:,3),maps{p}, ...
        'Parent',ax,'FaceColor','interp','EdgeColor','none');
    axis(ax,'equal','off');
    view(ax,35,20);
    shading(ax,'interp');
    if p<=3
        clim(ax,mapLimits);
    else
        clim(ax,errorLimits);
    end
    colorbar(ax);
    title(ax,mapTitles{p});
end
ax = nexttile(tl);
axis(ax,'off');
text(ax,0,0.8,sprintf('vMF K=1 RMSE: %.4f\nMLP RMSE: %.4f', ...
    rmseVMFmap,rmseMLPmap),'FontSize',13,'VerticalAlignment','top');
colormap(fig,turbo);
sgtitle(tl,sprintf('Subject %d | Fold %d | Ear %d | %.1f Hz', ...
    cfg.vizSubjectID,fold,ear,D.freqHz(j)));

fprintf('Subject %d, ear %d, %.1f Hz: vMF %.4f; MLP %.4f\n', ...
    cfg.vizSubjectID,ear,D.freqHz(j),rmseVMFmap,rmseMLPmap);
