%% ===== 0. SETTINGS AND DATA (RUN ONCE PER MATLAB SESSION) =====
% DIRECT full-band HRTF magnitude prediction: NO output PCA decoder.
%
% Input: 10 or 20 selected frequencies (2-10 kHz), K=1 vMF per frequency.
%        [mu_x,mu_y,mu_z,log1p(kappa),log1p(scale)] x N + ear ID.
%        Each (subject,ear) provides ONE training observation.
% Output: all 2049 nonnegative FFT frequencies x 64 spatial directions
%         = 131136 magnitude values in ONE forward pass.
%
% The network DIRECTLY predicts the entire output vector. A scalar target
% scaling is inverted after inference; there is NO PCA output basis,
% decoder, latent PCA score prediction, or target-frequency input.
% PCA on raw K=10 maps is still used ONLY to pick informative INPUT bands
% (computed anew using training subjects inside each fold).
%
% Run section 0 once, then sections 1, 2, 3 in the same MATLAB session.
% Dependencies: SOFAload, real_sh_matrix; K=1 vMF .mat file and saved
% subject_centered_pca.mat with raw K=10 maps for INPUT selection.
% Requires Deep Learning Toolbox for trainNetwork.

clear; close all; clc;

cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.dataDir = fullfile(fileparts(cfg.rootDir), 'HUTUBS', 'HRIRs');
cfg.vmfFile = fullfile(cfg.rootDir, 'resultsbackups', 'vmf_fixed_K=1_full.mat');
cfg.pcaFile = fullfile(cfg.rootDir, 'results', ...
    'vmf_subject_centered_pca', 'subject_centered_pca.mat');
% New directory: NEVER mix direct models with old PCA-decoder results.
cfg.outDir = fullfile(cfg.rootDir, 'results', 'vmf_all_in_one_fullband_direct_v1');

cfg.inputRangeHz = [2000 10000];
cfg.bandCounts = [10 20];
cfg.minSpacingHz = 200;
cfg.nFolds = 6;
cfg.nValSubjects = 10;
cfg.seed = 42;
cfg.foldsToTrain = 1:6;      % For a smoke test use 1, then restore 1:6.
cfg.foldsToCompare = 1:6;    % Compare only folds already trained.
cfg.hiddenWidth = 128;
cfg.headWidth = 32;          % Trainable last hidden layer; NOT PCA PCs.
cfg.dropoutRate = 0.10;
cfg.maxEpochs = 250;
cfg.batchSize = 8;
cfg.learnRate = 5e-4;
cfg.weightDecay = 1e-3;
cfg.validationPatience = 25;
cfg.dbFloor = 1e-4;         % Only for evaluation in dB.
cfg.vizBands = 10;
cfg.vizSubjectID = 3;
cfg.vizEar = 1;              % 1 = left; 2 = right.
cfg.vizFreqHz = 5000;

if ~isfolder(cfg.outDir), mkdir(cfg.outDir); end

% Source metadata and INPUT-frequency-selection maps (saved PC1 weights are NOT
% used: frequency-selection PCA is recomputed on training subjects per fold).
V = load(cfg.vmfFile, 'allModels','subjectIDs','frequencies', ...
    'freqBins','Nfft','L');
P = load(cfg.pcaFile, 'X','subjects','freqHz','dirs64', ...
    'featureMode','components','ear');

D.subjectIDs = V.subjectIDs(:);
D.nSubjects = numel(D.subjectIDs);
D.nEars = 2;
D.Nfft = double(V.Nfft);
D.L = double(V.L);
D.dirs = double(P.dirs64);
D.nDirs = size(D.dirs,1);
D.nFreq = D.Nfft/2 + 1;        % Include DC and Nyquist: FULL band
D.freqBins = (1:D.nFreq).';   % MATLAB 1-based FFT bins
D.nOutput = D.nFreq * D.nDirs;

vmfBins = double(V.freqBins(:));
vmfHz = double(V.frequencies(:));
assert(isequal(vmfBins, (2:D.nFreq).'), ...
    'Expected complete positive-frequency K=1 vMF dataset (FFT bins 2:Nyquist).');
assert(numel(vmfHz)==numel(vmfBins) && all(diff(vmfHz)>0), ...
    'Invalid vMF frequency metadata.');
D.fs = median(vmfHz./(vmfBins-1)) * D.Nfft;
D.freqHz = (D.freqBins-1) * D.fs/D.Nfft;
assert(max(abs(D.freqHz(2:end)-vmfHz))<1e-4, ...
    'K=1 frequency grid is inconsistent with Nfft.');
assert(D.nDirs==64 && size(D.dirs,2)==3 && ...
    max(abs(vecnorm(D.dirs,2,2)-1))<1e-5, ...
    'Expected 64 unit directions from saved PCA.');
assert(strcmpi(char(P.featureMode),'raw') && ...
    isequal(P.components(:),(1:10).') && ismember(P.ear,1:2), ...
    'Expected raw K=10 PCA spatial source from one ear.');
assert(size(P.X,1)==numel(P.subjects) && ...
    size(P.X,2)==64 && size(P.X,3)==numel(P.freqHz), ...
    'Unexpected spatial PCA source dimensions.');
assert(all(isfinite(P.X(:))), 'PCA source contains NaN or Inf.');
assert(numel(unique(D.subjectIDs))==D.nSubjects, 'Duplicate subject IDs.');

% Match every candidate frequency to BOTH source datasets.
selectionVMFPos = find(vmfHz>=cfg.inputRangeHz(1) & ...
    vmfHz<=cfg.inputRangeHz(2));
D.inputFreqHz = vmfHz(selectionVMFPos);
D.inputFFTbins = vmfBins(selectionVMFPos);
D.nCandidates = numel(selectionVMFPos);
assert(D.nCandidates>=max(cfg.bandCounts), 'Not enough input candidates.');
[isFound, pSubjectPos] = ismember(D.subjectIDs, P.subjects(:));
assert(all(isFound), 'Some subjects are missing from the PCA source.');
pcaHz = double(P.freqHz(:));
[deltaHz, pFreqPos] = min(abs(bsxfun(@minus, ...
    pcaHz(:), D.inputFreqHz(:).')), [], 1);
pFreqPos = pFreqPos(:);
assert(all(deltaHz(:)<D.fs/D.Nfft/2+1e-4) && ...
    numel(unique(pFreqPos))==D.nCandidates, ...
    'PCA and K=1 input-frequency grids do not align.');

% Retain only the PCA maps needed for input frequency selection.
D.pcaMaps = single(P.X(pSubjectPos,:,pFreqPos)); % subject x 64 x candidate
D.pcaEar = P.ear;

% Precompute 5 NONCONSTANT K=1 features at each candidate frequency.
% For K=1 the mixture weight pi=1 is constant, so it is omitted;
% the actual 5 features are [mu_x,mu_y,mu_z,log1p(kappa),log1p(scale)].
D.vmfFeatures = zeros(D.nSubjects,D.nCandidates,2,5,'single');
for s=1:D.nSubjects
    for k=1:D.nCandidates
        for ear=1:2
            m=V.allModels{s,selectionVMFPos(k),ear};
            assert(m.K==1 && numel(m.kappa)==1 && numel(m.mu)==3, ...
                'Expected K=1 models for all candidates.');
            feat=[double(m.mu(:).'),log1p(double(m.kappa)), ...
                log1p(double(m.scale))];
            assert(all(isfinite(feat)), 'Invalid K=1 input features.');
            D.vmfFeatures(s,k,ear,:)=reshape(single(feat),1,1,1,5);
        end
    end
end
clear V P selectionVMFPos vmfBins vmfHz pcaHz pFreqPos pSubjectPos ...
    deltaHz isFound m feat s k ear

% The output is ORIGINAL SOFA -> complex SH interpolation -> magnitude.
% Unlike the prior experiment, DC is INCLUDED (2049 bins for Nfft=4096).
% One-time on-disk cache avoids repeating SOFA reconstruction each run.
cacheFile = fullfile(cfg.outDir,'original_fullband_magnitude64.mat');
% Reuse the original experiment's VERIFIED target cache if available.
legacyCache = fullfile(cfg.rootDir,'results', ...
    'vmf_all_in_one_fullband_pca_v1','original_fullband_magnitude64.mat');
if ~isfile(cacheFile) && isfile(legacyCache)
    cacheFile = legacyCache;      % Read-only reuse; no old decoder is loaded.
end
if isfile(cacheFile)
    T=load(cacheFile,'M4','subjectIDs','freqBins','dirs','Nfft','L');
    assert(isequal(T.subjectIDs(:),D.subjectIDs) && ...
        isequal(T.freqBins(:),D.freqBins) && ...
        isequal(size(T.dirs),size(D.dirs)) && ...
        max(abs(T.dirs(:)-D.dirs(:)))<1e-10 && ...
        T.Nfft==D.Nfft && T.L==D.L, ...
        'Saved HRTF cache is incompatible. Choose a new outDir.');
    M4=T.M4;
    clear T
else
    [az64,el64,~] = cart2sph(D.dirs(:,1),D.dirs(:,2),D.dirs(:,3));
    Y64 = real_sh_matrix(D.L,az64,el64);
    M4=zeros(D.nSubjects,D.nFreq,2,D.nDirs,'single');
    for s=1:D.nSubjects
        id=D.subjectIDs(s);
        sofaPath=fullfile(cfg.dataDir,sprintf('pp%d_HRIRs_measured.sofa',id));
        if ~isfile(sofaPath)
            sofaPath=fullfile(cfg.dataDir,sprintf('pp%03d_HRIRs_measured.sofa',id));
        end
        assert(isfile(sofaPath), 'SOFA file missing for subject %d.',id);
        sofa=SOFAload(sofaPath);
        assert(abs(double(sofa.Data.SamplingRate)-D.fs)<1e-4, ...
            'Sampling rate mismatch for subject %d.',id);
        Ymeas=real_sh_matrix(D.L,deg2rad(sofa.SourcePosition(:,1)), ...
            deg2rad(sofa.SourcePosition(:,2)));
        for ear=1:2
            h=squeeze(sofa.Data.IR(:,ear,:));
            H=fft(h,D.Nfft,2);
            coeff=Ymeas\H(:,D.freqBins);
            magnitude=abs(Y64*coeff);  % 64 directions x 2049 frequencies
            M4(s,:,ear,:)=reshape(single(magnitude.'), ...
                [1,D.nFreq,1,D.nDirs]);
        end
        fprintf('SOFA target subject %d/%d\n',s,D.nSubjects);
    end
    subjectIDs=D.subjectIDs; freqBins=D.freqBins;
    dirs=D.dirs; Nfft=D.Nfft; L=D.L;
    save(cacheFile,'M4','subjectIDs','freqBins','dirs','Nfft','L','-v7.3');
    clear subjectIDs freqBins dirs Nfft L az64 el64 Y64
end
assert(isequal(size(M4),[D.nSubjects,D.nFreq,2,D.nDirs]) && ...
    all(isfinite(M4(:))) && all(M4(:)>=0), ...
    'Invalid full-band HRTF magnitude target.');

% FIXED output order: for each sample, 64 directions at frequency bin 1,
% then 64 directions at bin 2, ..., up to Nyquist.
% FIXED row order: all left-ear subjects, then all right-ear subjects.
D.Y = reshape(permute(M4,[1 3 4 2]), ...
    D.nSubjects*2,D.nOutput);  % (subject,ear) x (dir,freq)
% Runtime checks of BOTH ear ordering and the first/last frequency blocks.
assert(isequal(D.Y(1,1:D.nDirs), ...
        reshape(M4(1,1,1,:),1,D.nDirs)) && ...
    isequal(D.Y(D.nSubjects+1,end-D.nDirs+1:end), ...
        reshape(M4(1,end,2,:),1,D.nDirs)), ...
    'Output vector ordering is incorrect.');
clear M4

% Deterministic subject-level CV: each subject is tested in ONE fold only.
cv.subjectIDs=D.subjectIDs;
cv.foldID=zeros(D.nSubjects,1);
cv.trainIdx=cell(cfg.nFolds,1);
cv.valIdx=cell(cfg.nFolds,1);
cv.testIdx=cell(cfg.nFolds,1);
rng(cfg.seed);
perm=randperm(D.nSubjects);
cv.foldID(perm)=mod(0:D.nSubjects-1,cfg.nFolds)+1;
for fold=1:cfg.nFolds
    cv.testIdx{fold}=find(cv.foldID==fold);
    available=find(cv.foldID~=fold);
    rng(cfg.seed+10*fold);
    available=available(randperm(numel(available)));
    cv.valIdx{fold}=sort(available(1:cfg.nValSubjects));
    cv.trainIdx{fold}=setdiff((1:D.nSubjects)', ...
        [cv.valIdx{fold};cv.testIdx{fold}]);
    assert(isempty(intersect(cv.trainIdx{fold},cv.valIdx{fold})) && ...
        isempty(intersect(cv.trainIdx{fold},cv.testIdx{fold})) && ...
        isempty(intersect(cv.valIdx{fold},cv.testIdx{fold})), ...
        'CV subjects overlap.');
end
assert(all(accumarray(cv.foldID,1,[cfg.nFolds,1])==D.nSubjects/cfg.nFolds), ...
    'Expected equal-sized test folds.');
clear perm available fold

% Reject results from any differently configured experiment.
spec.version = 2;          % Direct-output model, incompatible with old PCA run.
spec.subjectIDs = D.subjectIDs;
spec.freqBins = D.freqBins;
spec.dirs = D.dirs;
spec.pcaEar = D.pcaEar;    % Used for input frequency selection ONLY.
spec.pcaFile = cfg.pcaFile;
spec.vmfFile = cfg.vmfFile;
spec.inputRangeHz = cfg.inputRangeHz;
spec.bandCounts = cfg.bandCounts;
spec.minSpacingHz = cfg.minSpacingHz;
spec.nFolds = cfg.nFolds;
spec.nValSubjects = cfg.nValSubjects;
spec.seed = cfg.seed;
spec.network = [cfg.hiddenWidth,cfg.headWidth,cfg.dropoutRate, ...
    cfg.maxEpochs,cfg.batchSize,cfg.learnRate,cfg.weightDecay, ...
    cfg.validationPatience];
spec.dbFloor = cfg.dbFloor;
manifest = fullfile(cfg.outDir,'experiment_manifest.mat');
if isfile(manifest)
    A = load(manifest,'spec','cv');
    assert(isequaln(A.spec,spec) && isequaln(A.cv,cv), ...
        'Experiment settings changed. Choose a fresh cfg.outDir.');
    clear A
else
    assert(isempty(dir(fullfile(cfg.outDir,'N*'))), ...
        'Old N* results found without manifest. Choose a fresh outDir.');
    save(manifest,'spec','cv','-v7.3');
end

fprintf('\nDIRECT full-band ready: %d subjects; %d frequencies; %d directions.\n', ...
    D.nSubjects,D.nFreq,D.nDirs);
fprintf('Input sizes: %d / %d; output: %d values per subject-ear.\n', ...
    5*cfg.bandCounts(1)+1,5*cfg.bandCounts(2)+1,D.nOutput);
fprintf('Head parameters (weights only): %.2f million.\n', ...
    cfg.headWidth*D.nOutput/1e6);
fprintf('Run section 1 (train), 2 (compare), 3 (visualize).\n');

%% ===== 1. TRAIN: vMF + EAR -> DIRECT FULL-BAND HRTF =====
% Each subject-ear has a 131136-dimensional TARGET in magnitude units.
% The network has a fullyConnectedLayer(131136), trained end to end.
% There is NO projection onto PCA output components.

for fold = cfg.foldsToTrain
    tr = cv.trainIdx{fold}; va = cv.valIdx{fold}; te = cv.testIdx{fold};
    trRows = [tr;tr+D.nSubjects];
    vaRows = [va;va+D.nSubjects];
    teRows = [te;te+D.nSubjects];
    fprintf('\n=== Direct fold %d / %d ===\n',fold,cfg.nFolds);

    % Select INPUT frequencies using only TRAIN subjects (no leakage).
    % This selection PCA is unrelated to the HRTF output representation.
    pc = double(D.pcaMaps(tr,:,:));
    pc = bsxfun(@minus,pc,mean(pc,1));
    pcPool = reshape(permute(pc,[1 3 2]),[],D.nDirs);
    cov64 = pcPool.'*pcPool;
    cov64 = (cov64+cov64.')/2;
    [U64,e64] = eig(cov64,'vector');
    [~,iPC] = max(real(e64));
    pc1 = reshape(pcPool*U64(:,iPC),numel(tr),D.nCandidates);
    pc1Variance = var(pc1,0,1).';
    [~,order] = sort(pc1Variance,'descend');
    chosen = zeros(max(cfg.bandCounts),1);
    count = 0;
    for k = 1:numel(order)
        candidate = order(k);
        if count==0 || all(abs(D.inputFreqHz(candidate) - ...
                D.inputFreqHz(chosen(1:count)))>=cfg.minSpacingHz)
            count = count+1;
            chosen(count) = candidate;
            if count==numel(chosen),break;end
        end
    end
    assert(count==max(cfg.bandCounts),'Not enough separated input bands.');

    % The only output scaling is ONE scalar, estimated from training data.
    % Inverse scaling is a simple multiplication, NOT a PCA decoder.
    targetScale = single(max(sqrt(mean(double(D.Y(trRows,:)).^2,'all')),1e-6));
    Ytr = D.Y(trRows,:)./targetScale;
    Yva = D.Y(vaRows,:)./targetScale;
    assert(isequal(size(Ytr),[numel(trRows),D.nOutput]) && ...
        isequal(size(Yva),[numel(vaRows),D.nOutput]) && ...
        all(isfinite(Ytr(:))) && all(isfinite(Yva(:))), ...
        'Invalid direct HRTF training targets.');

    % Baseline is calculated on TRAIN subjects and stored for comparison.
    meanByEar = zeros(2,D.nOutput,'single');
    meanByEar(1,:) = mean(D.Y(tr,:),1);
    meanByEar(2,:) = mean(D.Y(tr+D.nSubjects,:),1);

    for nBands = cfg.bandCounts
        selected = sort(chosen(1:nBands));  % Stable ascending-frequency order.
        selectedHz = D.inputFreqHz(selected);
        selectedFFTbins = D.inputFFTbins(selected);
        nInputs = 5*nBands+1;              % + ear ID; NO target frequency.

        X3 = zeros(D.nSubjects,2,nInputs,'single');
        for b = 1:nBands
            % Five K=1 features per frequency:
            % [mu_x,mu_y,mu_z,log1p(kappa),log1p(scale)]
            X3(:,:,(b-1)*5+(1:5)) = reshape( ...
                D.vmfFeatures(:,selected(b),:,:),D.nSubjects,2,5);
        end
        X3(:,1,end) = 0;
        X3(:,2,end) = 1;
        Xall = reshape(X3,D.nSubjects*2,nInputs);
        assert(isequal(Xall(1,1:5), ...
            reshape(D.vmfFeatures(1,selected(1),1,:),1,5)) && ...
            Xall(1,end)==0 && Xall(D.nSubjects+1,end)==1, ...
            'Input feature or ear ordering is incorrect.');

        meanX = mean(double(Xall(trRows,:)),1);
        stdX = max(std(double(Xall(trRows,:)),0,1),1e-6);
        Xtr = single((double(Xall(trRows,:))-meanX)./stdX);
        Xva = single((double(Xall(vaRows,:))-meanX)./stdX);
        Xte = single((double(Xall(teRows,:))-meanX)./stdX);
        assert(all(isfinite(Xtr(:))) && all(isfinite(Xva(:))) && ...
            all(isfinite(Xte(:))),'Non-finite vMF features.');
        fprintf('Fold %d | Top %d frequencies (Hz): %s\n', ...
            fold,nBands,mat2str(round(selectedHz(:).')));

        % DIRECT REGRESSION: final FC layer has D.nOutput outputs.
        % The 32-unit hidden layer is TRAINABLE, not a precomputed PCA basis.
        layers = [
            featureInputLayer(nInputs,'Normalization','none','Name','vmf_ear')
            fullyConnectedLayer(cfg.hiddenWidth,'Name','fc1')
            reluLayer('Name','relu1')
            dropoutLayer(cfg.dropoutRate,'Name','drop1')
            fullyConnectedLayer(cfg.hiddenWidth,'Name','fc2')
            reluLayer('Name','relu2')
            fullyConnectedLayer(cfg.headWidth,'Name','fc3')
            reluLayer('Name','relu3')
            fullyConnectedLayer(D.nOutput,'Name','direct_fullband_hrtf')
            regressionLayer('Name','magnitude_mse')
        ];
        options = trainingOptions('adam', ...
            'MaxEpochs',cfg.maxEpochs, ...
            'MiniBatchSize',cfg.batchSize, ...
            'InitialLearnRate',cfg.learnRate, ...
            'L2Regularization',cfg.weightDecay, ...
            'Shuffle','every-epoch', ...
            'ValidationData',{Xva,Yva}, ...
            'ValidationFrequency',max(1,ceil(size(Xtr,1)/cfg.batchSize)), ...
            'ValidationPatience',cfg.validationPatience, ...
            'Verbose',false,'Plots','none');

        rng(cfg.seed+1000*fold+nBands);
        [net,trainInfo] = trainNetwork(Xtr,Ytr,layers,options);
        % RAW network outputs are the full 131136-value vector.
        predScaled = predict(net,Xte,'MiniBatchSize',cfg.batchSize);
        rawMagnitude = single(predScaled).*targetScale;
        negativePercent = 100*nnz(rawMagnitude<0)/numel(rawMagnitude);
        % Magnitude cannot be negative; clamp only at inference/evaluation.
        predictedMagnitude = max(rawMagnitude,single(0));
        assert(isequal(size(predictedMagnitude),[numel(teRows),D.nOutput]) ...
            && all(isfinite(predictedMagnitude(:))), ...
            'Direct prediction has the wrong shape or non-finite values.');

        foldResult.version = spec.version;
        foldResult.fold = fold;
        foldResult.nBands = nBands;
        foldResult.trainIDs = D.subjectIDs(tr);
        foldResult.valIDs = D.subjectIDs(va);
        foldResult.testIDs = D.subjectIDs(te);
        foldResult.inputHz = selectedHz(:);
        foldResult.inputFFTbins = selectedFFTbins(:);
        foldResult.outputFreqBins = D.freqBins;
        foldResult.nDirs = D.nDirs;
        foldResult.nOutput = D.nOutput;
        foldResult.predictedMagnitude = predictedMagnitude; % Direct test output.
        foldResult.meanByEar = meanByEar;               % Mean-only baseline.
        foldResult.net = net;                          % For new inputs.
        foldResult.meanX = single(meanX);
        foldResult.stdX = single(stdX);
        foldResult.targetScale = targetScale;
        foldResult.negativeRawPercent = negativePercent;
        foldResult.trainInfo = trainInfo;
        foldResult.pc1Variance = single(pc1Variance);
        foldResult.pc1VarianceHz = D.inputFreqHz;

        bandDir = fullfile(cfg.outDir,sprintf('N%d',nBands));
        if ~isfolder(bandDir),mkdir(bandDir);end
        save(fullfile(bandDir,sprintf('fold_%d.mat',fold)), ...
            'foldResult','-v7.3');
        fprintf(['Saved DIRECT fold %d, Top %d; %d test subjects; ', ...
            'raw negatives %.2f%%.\n'],fold,nBands,numel(te),negativePercent);
        clear X3 Xall Xtr Xva Xte meanX stdX layers options net trainInfo ...
            predScaled rawMagnitude predictedMagnitude foldResult ...
            selected selectedHz selectedFFTbins
    end
    clear tr va te trRows vaRows teRows pc pcPool cov64 U64 e64 iPC ...
        pc1 pc1Variance order chosen count Ytr Yva targetScale meanByEar
end

%% ===== 2. COMPARE: TEST ERRORS OVER ALL 2049 FREQUENCIES =====
% Top10/Top20 DIRECT output vs train-only mean HRTF baseline.
% Linear-magnitude RMSE, dB-magnitude RMSE, spatial correlation.
% No PCA oracle because there is NO output PCA model.

summary = struct();
figLinear = figure('Color','w','Name','Direct full-band HRTF: linear RMSE');
axLinear = axes(figLinear); hold(axLinear,'on');
figDb = figure('Color','w','Name','Direct full-band HRTF: dB RMSE');
axDb = axes(figDb); hold(axDb,'on');
figCorr = figure('Color','w','Name','Direct full-band HRTF: spatial correlation');
axCorr = axes(figCorr); hold(axCorr,'on');

for nBands = cfg.bandCounts
    sseLin = zeros(D.nFreq,1);
    sseDb = zeros(D.nFreq,1);
    sseMeanLin = zeros(D.nFreq,1);
    sseMeanDb = zeros(D.nFreq,1);
    corrSum = zeros(D.nFreq,1);
    corrCount = zeros(D.nFreq,1);
    nExamples = 0;
    negativeRaw = 0;
    checked = false(D.nSubjects,1);

    for fold = cfg.foldsToCompare
        fModel = fullfile(cfg.outDir,sprintf('N%d',nBands), ...
            sprintf('fold_%d.mat',fold));
        assert(isfile(fModel),'Missing Top%d fold %d. Train it first.', ...
            nBands,fold);
        A = load(fModel,'foldResult'); F = A.foldResult;
        te = cv.testIdx{fold};
        assert(F.version==spec.version && F.fold==fold && ...
            F.nBands==nBands && ...
            isequal(F.testIDs(:),D.subjectIDs(te)) && ...
            isequal(F.trainIDs(:),D.subjectIDs(cv.trainIdx{fold})) && ...
            isequal(F.valIDs(:),D.subjectIDs(cv.valIdx{fold})) && ...
            isequal(F.outputFreqBins(:),D.freqBins) && ...
            F.nDirs==D.nDirs && F.nOutput==D.nOutput && ...
            isequal(size(F.predictedMagnitude),[2*numel(te),D.nOutput]) ...
            && isequal(size(F.meanByEar),[2,D.nOutput]), ...
            'Saved direct model has incompatible dimensions/fold.');
        assert(~any(checked(te)),'Duplicate test subjects.');
        checked(te) = true;
        rows = [te;te+D.nSubjects];
        ears = [ones(numel(te),1);2*ones(numel(te),1)];
        actual = double(D.Y(rows,:));
        pred = double(F.predictedMagnitude);
        avg = double(F.meanByEar(ears,:));
        assert(all(isfinite(pred(:))) && all(pred(:)>=0), ...
            'Invalid predicted magnitudes.');

        % All matrices are [sample,dir,freq], with 64 dirs per frequency.
        actual3 = reshape(actual,[],D.nDirs,D.nFreq);
        pred3 = reshape(pred,[],D.nDirs,D.nFreq);
        avg3 = reshape(avg,[],D.nDirs,D.nFreq);
        sseLin = sseLin+reshape(sum(sum((pred3-actual3).^2,1),2),[],1);
        sseMeanLin = sseMeanLin+reshape(sum(sum((avg3-actual3).^2,1),2),[],1);

        % dB RMSE uses a documented magnitude floor; it is a separate metric.
        actualDb = 20*log10(max(actual3,cfg.dbFloor));
        predDb = 20*log10(max(pred3,cfg.dbFloor));
        avgDb = 20*log10(max(avg3,cfg.dbFloor));
        sseDb = sseDb+reshape(sum(sum((predDb-actualDb).^2,1),2),[],1);
        sseMeanDb = sseMeanDb+ ...
            reshape(sum(sum((avgDb-actualDb).^2,1),2),[],1);

        % Pearson correlation across the 64 directions at EACH frequency.
        centeredActual = actual3-mean(actual3,2);
        centeredPred = pred3-mean(pred3,2);
        numerator = sum(centeredActual.*centeredPred,2);
        denominator = sqrt(sum(centeredActual.^2,2).*sum(centeredPred.^2,2));
        valid = denominator>1e-12;
        corrValues = zeros(size(numerator));
        corrValues(valid) = numerator(valid)./denominator(valid);
        corrSum = corrSum+reshape(sum(corrValues,1),[],1);
        corrCount = corrCount+reshape(sum(valid,1),[],1);
        nExamples = nExamples+numel(rows);
        negativeRaw = negativeRaw+F.negativeRawPercent*numel(rows);
        clear A F te rows ears actual pred avg actual3 pred3 avg3 ...
            actualDb predDb avgDb centeredActual centeredPred numerator ...
            denominator valid corrValues
    end

    name = sprintf('N%d',nBands);
    summary.(name).nTestSubjects = nnz(checked);
    summary.(name).rmseFreq = sqrt(sseLin/(nExamples*D.nDirs));
    summary.(name).baselineFreq = sqrt(sseMeanLin/(nExamples*D.nDirs));
    summary.(name).rmseDbFreq = sqrt(sseDb/(nExamples*D.nDirs));
    summary.(name).baselineDbFreq = sqrt(sseMeanDb/(nExamples*D.nDirs));
    summary.(name).corrFreq = corrSum./max(corrCount,1);
    summary.(name).corrFreq(corrCount==0) = NaN;
    summary.(name).rmse = sqrt(sum(sseLin)/(nExamples*D.nOutput));
    summary.(name).baselineRMSE = sqrt(sum(sseMeanLin)/(nExamples*D.nOutput));
    summary.(name).rmseDb = sqrt(sum(sseDb)/(nExamples*D.nOutput));
    summary.(name).baselineDbRMSE = sqrt(sum(sseMeanDb)/(nExamples*D.nOutput));
    summary.(name).meanSpatialCorr = sum(corrSum)/max(sum(corrCount),1);
    summary.(name).negativeRawPercent = negativeRaw/nExamples;

    plot(axLinear,D.freqHz,summary.(name).rmseFreq,'LineWidth',1.5, ...
        'DisplayName',sprintf('Direct: Top %d',nBands));
    plot(axDb,D.freqHz,summary.(name).rmseDbFreq,'LineWidth',1.5, ...
        'DisplayName',sprintf('Direct: Top %d',nBands));
    plot(axCorr,D.freqHz,summary.(name).corrFreq,'LineWidth',1.5, ...
        'DisplayName',sprintf('Direct: Top %d',nBands));
    fprintf(['Top %2d | tested %d subjects | linear RMSE %.4f ', ...
        '| mean baseline %.4f | dB RMSE %.2f dB | spatial r %.3f ', ...
        '| raw negative %.2f%%\n'],nBands,nnz(checked), ...
        summary.(name).rmse,summary.(name).baselineRMSE, ...
        summary.(name).rmseDb,summary.(name).meanSpatialCorr, ...
        summary.(name).negativeRawPercent);
end

first = sprintf('N%d',cfg.bandCounts(1));
plot(axLinear,D.freqHz,summary.(first).baselineFreq,'k--','LineWidth',1.2, ...
    'DisplayName','Mean HRTF (train subjects)');
plot(axDb,D.freqHz,summary.(first).baselineDbFreq,'k--','LineWidth',1.2, ...
    'DisplayName','Mean HRTF (train subjects)');
xlabel(axLinear,'Frequency (Hz)');
ylabel(axLinear,'RMSE (linear magnitude)');
title(axLinear,'Direct prediction | 64 directions | unseen subjects');
legend(axLinear,'Location','best');grid(axLinear,'on');
xlim(axLinear,[D.freqHz(1) D.freqHz(end)]);
xlabel(axDb,'Frequency (Hz)');
ylabel(axDb,'RMSE (dB magnitude)');
title(axDb,'Direct prediction | log-magnitude error | unseen subjects');
legend(axDb,'Location','best');grid(axDb,'on');
xlim(axDb,[D.freqHz(1) D.freqHz(end)]);
xlabel(axCorr,'Frequency (Hz)');
ylabel(axCorr,'Spatial Pearson r');
title(axCorr,'Correlation across 64 directions');
legend(axCorr,'Location','best');grid(axCorr,'on');
xlim(axCorr,[D.freqHz(1) D.freqHz(end)]);
ylim(axCorr,[-1 1]);
summary.freqHz = D.freqHz;
summary.folds = cfg.foldsToCompare(:);
summary.dbFloor = cfg.dbFloor;
save(fullfile(cfg.outDir,'comparison.mat'),'summary','-v7.3');

%% ===== 3. VISUALIZE ONE HELD-OUT SUBJECT AT ONE FREQUENCY =====
% The network predicts ALL frequencies simultaneously. We merely slice one
% of its 2049 frequency blocks for this diagnostic spherical plot.

nBands = cfg.vizBands;
assert(ismember(nBands,cfg.bandCounts),'Invalid vizBands.');
s = find(D.subjectIDs==cfg.vizSubjectID,1);
assert(~isempty(s),'Subject ID not found.');
fold = cv.foldID(s);
fModel = fullfile(cfg.outDir,sprintf('N%d',nBands), ...
    sprintf('fold_%d.mat',fold));
assert(isfile(fModel),'Missing trained direct model for subject/fold.');
A = load(fModel,'foldResult'); F = A.foldResult;
te = cv.testIdx{fold};
assert(F.version==spec.version && F.fold==fold && ...
    F.nBands==nBands && isequal(F.testIDs(:),D.subjectIDs(te)) && ...
    isequal(F.outputFreqBins(:),D.freqBins) && ...
    isequal(size(F.predictedMagnitude),[2*numel(te),D.nOutput]), ...
    'Saved prediction does not match the current data.');
t = find(F.testIDs==cfg.vizSubjectID,1);
assert(~isempty(t),'Subject not in the saved test predictions.');
ear = cfg.vizEar;
assert(ismember(ear,1:2),'Ear must be 1 or 2.');
[~,j] = min(abs(D.freqHz-cfg.vizFreqHz));
cols = (j-1)*D.nDirs+(1:D.nDirs);
row = t+(ear-1)*numel(te);
original = double(D.Y(s+(ear-1)*D.nSubjects,cols)).';
mlp = double(F.predictedMagnitude(row,cols)).';
avg = double(F.meanByEar(ear,cols)).';
errMLP = abs(original-mlp);
errMean = abs(original-avg);
limits = [min([original;mlp;avg]) max([original;mlp;avg])];
errLimits = [0 max([errMLP;errMean])];
if limits(2)<=limits(1), limits(2)=limits(1)+1e-6;end
if errLimits(2)<=errLimits(1),errLimits(2)=errLimits(1)+1e-6;end
tri = convhull(D.dirs);
values = {original,mlp,avg,errMLP,errMean};
names = {'Original HRTF','Direct MLP','Mean HRTF', ...
    '|Original - MLP|','|Original - Mean|'};
fig = figure('Color','w','Position',[100 100 1400 800]);
tile = tiledlayout(fig,2,3,'TileSpacing','compact');
for p = 1:5
    ax = nexttile(tile);
    trisurf(tri,D.dirs(:,1),D.dirs(:,2),D.dirs(:,3),values{p}, ...
        'Parent',ax,'FaceColor','interp','EdgeColor','none');
    axis(ax,'equal','off');view(ax,35,20);
    if p<=3,clim(ax,limits);else,clim(ax,errLimits);end
    colorbar(ax);title(ax,names{p});
end
ax = nexttile(tile);axis(ax,'off');
text(ax,0,0.85,sprintf(['Direct MLP RMSE: %.4f\nMean baseline RMSE: %.4f', ...
    '\nInput: %d vMF bands\nOutput: %d values'], ...
    sqrt(mean((original-mlp).^2)),sqrt(mean((original-avg).^2)), ...
    nBands,D.nOutput),'FontSize',12,'VerticalAlignment','top');
colormap(fig,turbo);
sgtitle(tile,sprintf('Direct Top %d | Subject %d | Ear %d | %.1f Hz', ...
    nBands,cfg.vizSubjectID,ear,D.freqHz(j)));
