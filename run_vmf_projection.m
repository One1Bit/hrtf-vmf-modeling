%% ===== vMF DATASET: FIRST N COMPONENTS ON A 64-POINT SPHERE =====
% Experiment requested by Gioele:
%   First run N=1, then repeat with N=2, N=3, ..., up to K.
%   Component 1 is the largest fitted pi weight (descending pi order).
%   NO residual-based selection, NO 80% threshold, NO subset search.
%
% Every model is already fitted with K components. We do NOT refit it.
% At each subject/frequency, reconstruct ONLY the first N components
% on the same 64 Fibonacci directions (without renormalizing their mass).
% Output: [subject x frequency x direction], plus 2D classifier tables.
%
% Dependencies: SOFAload, fibonacci_sphere, real_sh_matrix.

clear;
close all;
clc;

%% ===== 0. SETTINGS =====

datasetFile = fullfile('resultsbackups', 'vmf_fixed_K=10_full.mat');
dataDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/HUTUBS/HRIRs';
outDir = 'results';

analysisEar = 1;           % 1 = left, 2 = right
nProject = 64;             % Fixed spatial directions
freqStride = 1;            % 1 = all frequencies; 8 = faster Classification Learner dataset
maxSubjects = inf;         % inf = all available subjects (typically 96)

nComponentsToUse = 1;      % START HERE: 1, 2, ..., 10
% nComponentsToUse = 1:10; % Optional: build ALL cumulative variants in one run

% Hold out the same frequency indices for every subject.
testEvery = 5;
addFrequencyPredictor = true; % Set false to compare fairly with older 51-feature experiment

% Example to visualize after the dataset is built
plotSubjectID = 1;
plotFrequencyHz = 500;

assert(isfile(datasetFile), 'vMF dataset not found: %s', datasetFile);
assert(ismember(analysisEar,[1,2]), 'analysisEar must be 1 or 2');
assert(nProject >= 4 && nProject == floor(nProject));
assert(freqStride >= 1 && freqStride == floor(freqStride));
assert(testEvery >= 2 && testEvery == floor(testEvery));
if ~exist(outDir,'dir'), mkdir(outDir); end

%% ===== 1. LOAD FITTED vMF MODELS =====

D = load(datasetFile, 'allModels', 'subjectIDs', 'frequencies', ...
    'freqBins', 'dirs', 'Nfft', 'L');

nSubjects = min(numel(D.subjectIDs), maxSubjects);
subjectIDs = D.subjectIDs(1:nSubjects);
usedFreq = 1:freqStride:numel(D.frequencies);
frequencies = D.frequencies(usedFreq);
fftBins = D.freqBins(usedFreq);
nFreq = numel(usedFreq);

assert(nSubjects >= 2, 'Need at least two subjects for classification.');
assert(nFreq >= testEvery, 'Too few frequencies for the test split.');

firstModel = D.allModels{1,usedFreq(1),analysisEar};
K = numel(firstModel.pi);
componentCounts = unique(nComponentsToUse(:).','stable');
assert(~isempty(componentCounts), 'Specify at least one number of components.');
assert(all(componentCounts >= 1 & componentCounts <= K & ...
    componentCounts == floor(componentCounts)), ...
    'nComponentsToUse must contain integers from 1 to %d.', K);
nVariants = numel(componentCounts);

fprintf('Subjects: %d | Frequencies: %d | Ear: %d | Fitted K: %d\n', ...
    nSubjects,nFreq,analysisEar,K);
fprintf('First N components: %s (ranked by descending pi)\n', ...
    mat2str(componentCounts));

if nVariants > 1
    estimatedGiB = nSubjects*nFreq*nProject*nVariants*4/1024^3;
    fprintf('Multi-N tensor requires approximately %.2f GiB of RAM.\n', estimatedGiB);
end

%% ===== 2. SH PROJECTION GRID + STORAGE =====

[dirs64,az64,el64] = fibonacci_sphere(nProject);
Y64 = real_sh_matrix(D.L,az64,el64);

% Tensor axes: subject x frequency x spatial direction [x N variant]
X_measured = zeros(nSubjects,nFreq,nProject,'single');
X_full = zeros(nSubjects,nFreq,nProject,'single');
X_byCount = zeros(nSubjects,nFreq,nProject,nVariants,'single');

% Relative linear-magnitude reconstruction error and dB RMSE.
relativeErrorFull = zeros(nSubjects,nFreq,'single');
rmseFullDB = zeros(nSubjects,nFreq,'single');
relativeErrorByCount = zeros(nSubjects,nFreq,nVariants,'single');
rmseDBByCount = zeros(nSubjects,nFreq,nVariants,'single');

cachedSourcePositions = [];
projector64 = [];
startTime = tic;

%% ===== 3. PROJECT EVERY SUBJECT AND FREQUENCY =====

for s = 1:nSubjects
    subjectID = subjectIDs(s);
    sofaPath = fullfile(dataDir, ...
        sprintf('pp%d_HRIRs_measured.sofa',subjectID));
    assert(isfile(sofaPath), 'SOFA file not found: %s', sofaPath);

    sofa = SOFAload(sofaPath);
    sourcePositions = sofa.SourcePosition(:,1:2);

    % Convert measured HRIR -> HRTF -> SH -> shared 64-point sphere.
    if isempty(cachedSourcePositions) || ...
            ~isequal(sourcePositions,cachedSourcePositions)
        Ymeasured = real_sh_matrix(D.L, ...
            deg2rad(sourcePositions(:,1)), ...
            deg2rad(sourcePositions(:,2)));
        projector64 = Y64 * pinv(Ymeasured);
        cachedSourcePositions = sourcePositions;
    end

    fs = sofa.Data.SamplingRate;
    expectedHz = (double(fftBins(:))-1)*fs/D.Nfft;
    assert(max(abs(expectedHz-frequencies(:))) < 1e-2, ...
        'Frequency axis does not match the SOFA sampling rate.');

    h = squeeze(sofa.Data.IR(:,analysisEar,:));
    H = fft(h,D.Nfft,2);
    measuredAll = abs(projector64 * H(:,fftBins)); % nProject x nFreq

    for q = 1:nFreq
        j = usedFreq(q);
        model = D.allModels{s,j,analysisEar};
        assert(~isempty(model) && numel(model.pi)==K, ...
            'Missing model / K mismatch: subject=%d, freq index=%d', ...
            subjectID,j);

        y = double(measuredAll(:,q));

        % The existing vMF EM fitting sorts components by descending pi.
        % Sort again for safety while keeping pi, mu and kappa paired.
        [~,order] = sort(double(model.pi(:)),'descend');
        model.pi = model.pi(order);
        model.mu = model.mu(order,:);
        model.kappa = model.kappa(order);

        % Recover original absolute scale using the original fitting grid.
        % CRITICAL: normalization is fixed using ALL K components.
        % The first-N reconstruction must NOT be re-normalized to full scale.
        V_original = vmfComponentMatrix(D.dirs,model);
        V64 = vmfComponentMatrix(dirs64,model);
        normalizer = sum(V_original(:));
        assert(isfinite(normalizer) && normalizer > 0, ...
            'Invalid normalizer: subject=%d, bin=%d',subjectID,j);
        V64 = double(model.scale)/normalizer * V64; % 64 x K

        fullMap = sum(V64,2);
        X_measured(s,q,:) = single(y);
        X_full(s,q,:) = single(fullMap);

        relativeErrorFull(s,q) = single(norm(y-fullMap)/max(norm(y),eps));
        rmseFullDB(s,q) = single(spatialRMSEdB(y,fullMap));

        % Using first n components for each requested n, with no matching,
        % subset optimization, refitting, or omitted-component baseline.
        cumulativeMaps = cumsum(V64,2);
        for v = 1:nVariants
            n = componentCounts(v);
            selectedMap = cumulativeMaps(:,n);
            X_byCount(s,q,:,v) = single(selectedMap);
            relativeErrorByCount(s,q,v) = single( ...
                norm(y-selectedMap)/max(norm(y),eps));
            rmseDBByCount(s,q,v) = single( ...
                spatialRMSEdB(y,selectedMap));
        end
    end

    fprintf('Subject %d (%d/%d) | elapsed %.1f min\n', ...
        subjectID,s,nSubjects,toc(startTime)/60);
end

fprintf('Projection finished in %.1f minutes.\n',toc(startTime)/60);

%% ===== 4. SAVE 3D (OR 4D FOR MULTIPLE N) TENSORS =====

prefix = sprintf('vmf_projection%d_ear%d_firstN',nProject,analysisEar);
tensorFile = fullfile(outDir,[prefix '_tensor.mat']);

% For one chosen N, expose a convenient 3D tensor: [subjects x freq x 64]
if nVariants == 1
    X_selected = X_byCount(:,:,:,1);
    save(tensorFile, 'X_selected','X_measured','X_full', ...
        'componentCounts','subjectIDs','frequencies','usedFreq','dirs64', ...
        'analysisEar','nProject','K','freqStride', ...
        'relativeErrorFull','rmseFullDB', ...
        'relativeErrorByCount','rmseDBByCount','-v7.3');
else
    save(tensorFile, 'X_byCount','X_measured','X_full', ...
        'componentCounts','subjectIDs','frequencies','usedFreq','dirs64', ...
        'analysisEar','nProject','K','freqStride', ...
        'relativeErrorFull','rmseFullDB', ...
        'relativeErrorByCount','rmseDBByCount','-v7.3');
end
fprintf('Saved tensor: %s\n',tensorFile);

%% ===== 5. PREPARE SHARED TRAIN/TEST FREQUENCY SPLIT =====

nRows = nSubjects*nFreq;
rowSubjectIDs = repelem(subjectIDs(:),nFreq);
rowFrequencyHz = repmat(frequencies(:),nSubjects,1);

isTestFrequency = false(nFreq,1);
isTestFrequency(testEvery:testEvery:end) = true;
isTest = repmat(isTestFrequency,nSubjects,1);
isTrain = ~isTest;

% Predictor columns: 64 spatial values + optional frequency.
% SubjectID is always the classification target (not a predictor).
featureNames = cellstr(compose('Dir%02d',1:nProject));

X2full = flattenSpatialTensor(X_full,nSubjects,nFreq,nProject);
T_full = array2table(X2full,'VariableNames',featureNames);
if addFrequencyPredictor, T_full.FrequencyHz = rowFrequencyHz; end
T_full.SubjectID = categorical(rowSubjectIDs);
Train_full = T_full(isTrain,:);
Test_full = T_full(isTest,:);

% Separate baseline tables so they need not be duplicated across N.
baselineFile = fullfile(outDir,[prefix '_full_classification.mat']);
save(baselineFile,'Train_full','Test_full', ...
    'subjectIDs','frequencies','rowSubjectIDs','rowFrequencyHz', ...
    'isTrain','isTest','addFrequencyPredictor','-v7.3');

%% ===== 6. CLASSIFICATION TABLES FOR EACH N =====

for v = 1:nVariants
    n = componentCounts(v);
    Xone = X_byCount(:,:,:,v);
    X2selected = flattenSpatialTensor(Xone,nSubjects,nFreq,nProject);

    T_selected = array2table(X2selected,'VariableNames',featureNames);
    if addFrequencyPredictor
        T_selected.FrequencyHz = rowFrequencyHz;
    end
    T_selected.SubjectID = categorical(rowSubjectIDs);

    Train_selected = T_selected(isTrain,:);
    Test_selected = T_selected(isTest,:);

    classificationFile = fullfile(outDir, ...
        sprintf('%s_%02dcomponents_classification.mat',prefix,n));
    save(classificationFile,'Train_selected','Test_selected', ...
        'n','subjectIDs','frequencies','rowSubjectIDs', ...
        'rowFrequencyHz','isTrain','isTest', ...
        'addFrequencyPredictor','-v7.3');

    fprintf('First %d components: %d train / %d test rows | RMSE %.2f dB | %s\n', ...
        n,height(Train_selected),height(Test_selected), ...
        mean(double(rmseDBByCount(:,:,v)),'all'),classificationFile);
end

fprintf('Full-mixture RMSE: %.2f dB\n',mean(double(rmseFullDB(:))));

%% ===== 7. DIAGNOSTIC PLOTS =====

sPlot = find(subjectIDs==plotSubjectID,1);
if isempty(sPlot), sPlot=1; end
[~,qPlot] = min(abs(frequencies-plotFrequencyHz));

% Plot the first requested variant against measured and full mixture.
nPlot = componentCounts(1);
Mplot = double(squeeze(X_measured(sPlot,qPlot,:)));
Fplot = double(squeeze(X_full(sPlot,qPlot,:)));
Splot = double(squeeze(X_byCount(sPlot,qPlot,:,1)));

figure('Color','w');
t = tiledlayout(1,3,'TileSpacing','compact');
values = {Mplot,Splot,Fplot};
labels = {'Measured HRTF',sprintf('First %d vMF component(s)',nPlot), ...
    sprintf('All %d vMF components',K)};
limits = [min([Mplot;Splot;Fplot]),max([Mplot;Splot;Fplot])];
for p = 1:3
    ax = nexttile(t);
    scatter3(ax,dirs64(:,1),dirs64(:,2),dirs64(:,3), ...
        60,values{p},'filled');
    axis(ax,'equal'); grid(ax,'on'); view(ax,3);
    xlabel(ax,'x'); ylabel(ax,'y'); zlabel(ax,'z');
    title(ax,labels{p});
    if limits(2)>limits(1), caxis(ax,limits); end
    colorbar(ax);
end
colormap(turbo);
sgtitle(t,sprintf('Subject %d | %.1f Hz | Ear %d', ...
    subjectIDs(sPlot),frequencies(qPlot),analysisEar));

% When multiple N values are requested, compare mean reconstruction RMSE.
if nVariants > 1
    avgRmse = zeros(1,nVariants);
    for v = 1:nVariants
        values = double(rmseDBByCount(:,:,v));
        avgRmse(v) = mean(values(:));
    end
    figure('Color','w');
    plot(componentCounts,avgRmse,'-o','LineWidth',1.3);
    hold on;
    yline(mean(double(rmseFullDB(:))),'--','Full mixture');
    xlabel('Number of first components');
    ylabel('Mean spatial RMSE (dB)');
    title('Reconstruction accuracy versus component count');
    grid on;
end

fprintf('\nDONE. Tensor: %s\nFull baseline: %s\n',tensorFile,baselineFile);

%% ===== LOCAL FUNCTIONS =====

function X2 = flattenSpatialTensor(X3,nSubjects,nFreq,nProject)
% One row per subject-frequency pair; frequencies vary fastest per subject.
    X2 = reshape(permute(X3,[2 1 3]),nSubjects*nFreq,nProject);
end

function V = vmfComponentMatrix(dirs,model)
% pi-weighted vMF densities: 1 column per component.
% No normalization on this grid. Original scale is applied in main script.
    kap = double(model.kappa(:).');
    piWeight = double(model.pi(:).');
    mu = double(model.mu);
    assert(all(kap>=0) && all(piWeight>=0), ...
        'Invalid concentrations or mixture weights.');

    K = numel(kap);
    logC = -log(4*pi)*ones(1,K);
    mid = kap>=1e-8 & kap<50;
    high = kap>=50;
    logC(mid) = log(kap(mid))-log(4*pi)-log(sinh(kap(mid)));
    logC(high) = log(kap(high))-log(4*pi)-(kap(high)-log(2));

    exponent = (double(dirs)*mu.').*kap + ...
        log(max(piWeight,realmin)) + logC;
    V = exp(exponent);
end

function e = spatialRMSEdB(y,yHat)
    y = max(double(y),0);
    yHat = max(double(yHat),0);
    e = sqrt(mean((20*log10(y+1e-8)-20*log10(yHat+1e-8)).^2));
end
