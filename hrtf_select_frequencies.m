% Select ALL nested frequency sets from TRAIN-only vMF spatial PC1 scores.
% M8 subset M16 subset M32 subset M64 subset M128.
% Subject-wise six folds, both ears; uses existing R64 PCA METADATA ONLY
% (train indices, directions, FFT grid). PCA basis coefficients are NOT
% involved in frequency ranking. No network training or target fitting.
%
% IMPORTANT: cfg.overwrite=true REPLACES prior frequency selections.
% Rebuilt M32/M64/M128 need not match earlier experiments.

clear; clc;

% Settings
cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.folds = 1:6;
cfg.ears = 1:2;
cfg.rangeHz = [2000 10000];
cfg.counts = [8 16 32 64 128];
cfg.preferredSpacingHz = 200;
cfg.overwrite = true; % Rebuild ALL five sets consistently, replacing old MAT files.

cfg.vmfFile = fullfile(cfg.rootDir,'resultsbackups','vmf_fixed_K=10_full.mat');
cfg.pcaDir = fullfile(cfg.rootDir,'results','magnitude_linear_nmse_pca_basis_R64');
cfg.outDir = fullfile(cfg.rootDir,'results','vmf_fixed_frequency');

assert(isequal(cfg.counts,[8 16 32 64 128]) && ...
    all(ismember(cfg.folds,1:6)) && numel(unique(cfg.folds))==numel(cfg.folds) && ...
    all(ismember(cfg.ears,1:2)) && numel(unique(cfg.ears))==numel(cfg.ears) && ...
    cfg.preferredSpacingHz>0 && diff(cfg.rangeHz)>0, 'Invalid configuration.');
assert(isfile(cfg.vmfFile),'Missing vMF mixture MAT: %s',cfg.vmfFile);

% Preflight PCA metadata; a FULL R64 basis is NOT re-fitted by this script.
for ear=cfg.ears
    for fold=cfg.folds
        f = fullfile(cfg.pcaDir,sprintf('fold_%d_ear_%d.mat',fold,ear));
        assert(isfile(f),'Missing R64 PCA file: %s',f);
    end
end
if ~isfolder(cfg.outDir), mkdir(cfg.outDir); end
D = load(cfg.vmfFile,'allModels','subjectIDs','frequencies','freqBins');
subjectIDs = double(D.subjectIDs(:));
vmfHz = double(D.frequencies(:));
assert(numel(subjectIDs)==96 && numel(vmfHz)==2048 && ...
    isequal(size(D.allModels),[96 2048 2]) && all(diff(vmfHz)>0), ...
    'Unexpected vMF dataset layout.');
candidates = find(vmfHz>=cfg.rangeHz(1) & vmfHz<=cfg.rangeHz(2));
freq = vmfHz(candidates);
nF = numel(candidates);
assert(nF>=max(cfg.counts),'Not enough frequencies in requested band.');

% Select 8 -> 16 -> 32 -> 64 -> 128 using a shared PC1 ranking per fold/ear
for ear=cfg.ears
    for fold=cfg.folds
        fprintf('\n========== Ear %d | Fold %d ==========\n',ear,fold);
        pcaFile = fullfile(cfg.pcaDir,sprintf('fold_%d_ear_%d.mat',fold,ear));
        P = load(pcaFile,'meta');
        pm = P.meta;
        tr = double(pm.trainIdx(:));
        va = double(pm.valIdx(:));
        te = double(pm.testIdx(:));
        dirs = double(pm.dirs64);
        pcaHz = double(pm.freqHz(:));
        assert(strcmp(char(pm.targetMode),'magnitude_linear_nmse') && ...
            pm.latentDim==64 && pm.fold==fold && pm.ear==ear && ...
            numel(tr)==70 && numel(va)==10 && numel(te)==16 && ...
            isempty(intersect(tr,va)) && isempty(intersect(tr,te)) && ...
            isempty(intersect(va,te)) && ...
            isequal(double(pm.subjectIDs(:)),subjectIDs) && ...
            isequal(size(dirs),[64 3]) && numel(pcaHz)==2049 && ...
            max(abs(pcaHz(candidates+1)-freq))<0.05, ...
            'R64 metadata, split or FFT frequency grid mismatch.');

        fileNames = cell(numel(cfg.counts),1);
        exists = false(numel(cfg.counts),1);
        for a=1:numel(cfg.counts)
            M = cfg.counts(a);
            fileNames{a} = fullfile(cfg.outDir,sprintf( ...
                'frequency_%g_%g_M%d_fold%d_ear%d.mat', ...
                cfg.rangeHz(1),cfg.rangeHz(2),M,fold,ear));
            exists(a)=isfile(fileNames{a});
        end
        if ~cfg.overwrite
            if all(exists)
                prior = [];
                for a=1:numel(cfg.counts)
                    T=load(fileNames{a},'selection');
                    checkSelection(T.selection,cfg,D,pm,fold,ear,tr,subjectIDs);
                    assert(all(ismember(prior,double(T.selection.vmfIdx(:)))), ...
                        'Saved selections are not nested; set cfg.overwrite=true.');
                    prior=double(T.selection.vmfIdx(:));
                end
                fprintf('  All 5 saved sets validated; skipping.\n');
                continue;
            elseif any(exists)
                error(['Partially existing sets for fold%d ear%d. ', ...
                    'Set cfg.overwrite=true to rebuild all five consistently.'],fold,ear);
            end
        end

        X = zeros(numel(tr),64,nF,'single');
        for f=1:nF
            idx = candidates(f);
            for i=1:numel(tr)
                X(i,:,f)=single(vmfMap(D.allModels{tr(i),idx,ear},dirs)).';
            end
            if mod(f,500)==0 || f==nF
                fprintf('  TRAIN vMF maps: %d / %d frequencies\n',f,nF);
            end
        end

        % Original PC1 scoring: common spatial PC1 of centered train maps,
        % followed by between-subject variance of PC1 scores per frequency.
        Xc = double(X)-mean(double(X),1);
        Z = reshape(permute(Xc,[1 3 2]),[],64);
        C = Z.'*Z;
        C = (C+C.')/2;
        [V,L] = eig(C,'vector');
        [~,ip] = max(real(L));
        pcScores = reshape(Z*V(:,ip),numel(tr),nF);
        priority = var(pcScores,0,1).';
        assert(numel(priority)==nF && all(isfinite(priority(:))) && ...
            any(priority>0),'Invalid training PC1 frequency scores.');
        [~,order] = sort(priority,'descend');
        clear X Xc Z C V L pcScores

        fftStep = median(diff(pcaHz));
        preferredGap = max(1,ceil(cfg.preferredSpacingHz/fftStep-1e-10));
        prev = zeros(0,1);
        for a=1:numel(cfg.counts)
            M = cfg.counts(a);
            [found,seeds] = ismember(prev,candidates);
            assert(all(found),'Invalid nesting seed indices.');
            maxGap = min(preferredGap,max(1,floor(0.82*(nF-1)/(M-1))));
            [picked,gap] = coverageChoice(freq,priority,order,cfg.rangeHz, ...
                M,maxGap,seeds);
            vIdx = candidates(sort(picked));
            hz = vmfHz(vIdx);
            [errorHz,fftBins] = min(abs(pcaHz-hz.'),[],1);
            fftBins = fftBins(:);
            assert(max(errorHz(:))<0.05 && numel(unique(fftBins))==M, ...
                'FFT selection does not match vMF frequencies.');
            selection = struct('fold',fold,'ear',ear,'M',M, ...
                'rangeHz',cfg.rangeHz,'preferredSpacingHz',cfg.preferredSpacingHz, ...
                'spacingBins',gap,'minSpacingHz',min(diff(hz)), ...
                'vmfIdx',vIdx(:),'fftBins',fftBins(:),'freqHz',hz(:), ...
                'trainIdx',tr(:),'trainSubjectIDs',subjectIDs(tr), ...
                'source','train-only vMF spatial PC1 variance', ...
                'pcaFile',pcaFile,'nestedFrom',numel(prev), ...
                'coverageCells',M/2, ...
                'criterion','50% uniform-band coverage + PC1 ranking');
            checkSelection(selection,cfg,D,pm,fold,ear,tr,subjectIDs);
            assert(all(ismember(prev,vIdx)),'Nested frequency selection failed.');
            save(fileNames{a},'selection');
            prev = vIdx(:);
            fprintf('  Saved M%-3d | %6.1f - %7.1f Hz | min gap %.1f Hz\n', ...
                M,min(hz),max(hz),min(diff(hz)));
        end
    end
end
fprintf('\nDONE. Five nested selections for each fold and ear.\n');
fprintf('Existing selection files were %s.\n', ...
    ifText(cfg.overwrite,'replaced','preserved'));
fprintf('No neural encoder, PCA basis, or GT HRTF was fitted.\n');

%% Functions
function out=ifText(cond,a,b)
    if cond,out=a;else,out=b;end
end

function checkSelection(s,cfg,D,pm,fold,ear,tr,subjectIDs)
    M = double(s.M);
    vIdx = double(s.vmfIdx(:));
    bins = double(s.fftBins(:));
    hz = double(s.freqHz(:));
    vmfHz = double(D.frequencies(:));
    pcaHz = double(pm.freqHz(:));
    nCells = M/2;
    cells = min(nCells,max(1,floor((hz-cfg.rangeHz(1))/ ...
        (diff(cfg.rangeHz)/nCells))+1));
    counts = accumarray(cells(:),1,[nCells 1]);
    assert(s.fold==fold && s.ear==ear && ...
        isequal(double(s.rangeHz(:)),double(cfg.rangeHz(:))) && ...
        isequal(double(s.trainIdx(:)),double(tr(:))) && ...
        isequal(double(s.trainSubjectIDs(:)),double(subjectIDs(tr))) && ...
        numel(vIdx)==M && numel(bins)==M && numel(hz)==M && ...
        numel(unique(vIdx))==M && all(vIdx>=1 & vIdx<=numel(vmfHz)) && ...
        all(vIdx==round(vIdx)) && all(diff(vIdx)>0) && ...
        all(bins>=2 & bins<=numel(pcaHz)) && all(bins==round(bins)) && ...
        numel(unique(bins))==M && all(hz>=cfg.rangeHz(1) & hz<=cfg.rangeHz(2)) && ...
        all(counts>=1) && max(abs(vmfHz(vIdx)-hz))<0.05 && ...
        max(abs(pcaHz(bins)-hz))<0.05, ...
        'Invalid selection: fold %d ear %d M %d.',fold,ear,M);
end

function [chosen,gapUsed]=coverageChoice(freq,priority,order,rangeHz,M,maxGap,seeds)
    freq = double(freq(:));
    priority = double(priority(:));
    seeds = double(seeds(:));
    nF=numel(freq);
    nCells=M/2;
    cellID=min(nCells,max(1,floor((freq-rangeHz(1))/ ...
        (diff(rangeHz)/nCells))+1));
    assert(all(accumarray(cellID(:),1,[nCells 1])>=1), ...
        'Some requested coverage cells have no available frequencies.');
    score=(priority-min(priority))/max(max(priority)-min(priority),eps);
    chosen=zeros(0,1);
    gapUsed=0;
    for gap=maxGap:-1:1
        [test,ok]=chooseAtGap(freq,score,order,cellID,rangeHz,M,gap,seeds);
        if ok
            chosen=test;
            gapUsed=gap;
            return;
        end
    end
    error('Cannot choose %d nested frequencies under coverage constraints.',M);
end

function [chosen,ok]=chooseAtGap(freq,score,order,cellID,rangeHz,M,gap,seeds)
    nF=numel(freq);
    nCells=M/2;
    edges=linspace(rangeHz(1),rangeHz(2),nCells+1);
    chosen=seeds(:);
    ok=false;
    if numel(unique(chosen))~=numel(chosen) || ...
            any(chosen<1 | chosen>nF) || ...
            (numel(chosen)>1 && any(diff(sort(chosen))<gap))
        return;
    end
    available=true(nF,1);
    for k=chosen(:).'
        available(max(1,k-gap+1):min(nF,k+gap-1))=false;
    end
    covered=false(nCells,1);
    if ~isempty(chosen), covered(unique(cellID(chosen)))=true; end
    while any(~covered)
        missing=find(~covered);
        optionCounts=zeros(numel(missing),1);
        for j=1:numel(missing)
            optionCounts(j)=nnz(available & cellID==missing(j));
        end
        if any(optionCounts==0),return;end
        [~,j]=min(optionCounts);
        c=missing(j);
        candidates=find(available & cellID==c);
        mid=(edges(c)+edges(c+1))/2;
        halfWidth=(edges(c+1)-edges(c))/2;
        merit=score(candidates)-0.07*abs(freq(candidates)-mid)/halfWidth;
        [~,j]=max(merit);
        k=candidates(j);
        chosen(end+1,1)=k; %#ok<AGROW>
        covered(c)=true;
        available(max(1,k-gap+1):min(nF,k+gap-1))=false;
    end
    for j=1:numel(order)
        if numel(chosen)==M,break;end
        k=order(j);
        if available(k)
            chosen(end+1,1)=k; %#ok<AGROW>
            available(max(1,k-gap+1):min(nF,k+gap-1))=false;
        end
    end
    if numel(chosen)==M
        coverage=accumarray(cellID(chosen),1,[nCells 1]);
        ok=all(coverage>=1);
    end
end

function y=vmfMap(model,dirs)
    % Original PC1 selector convention: model.scale * normalized vMF density.
    % This uses spatial scores only; target fitting later uses ORIGINAL-grid
    % normalization (which is intentionally a different amplitude convention).
    assert(~isempty(model),'Missing K10 vMF mixture.');
    p=double(model.pi(:));
    mu=double(model.mu);
    kappa=double(model.kappa(:));
    amplitude=double(model.scale);
    assert(numel(p)==10 && isequal(size(mu),[10 3]) && ...
        numel(kappa)==10 && all(isfinite([p;mu(:);kappa;amplitude])) && ...
        all(p>=0) && all(kappa>=0) && amplitude>=0 && ...
        abs(sum(p)-1)<1e-2,'Invalid K10 mixture.');
    logits=(dirs*mu.').*kappa.'-logSphereZ(kappa).';
    y=amplitude*(exp(logits)*p);
    assert(isequal(size(y),[64 1]) && all(isfinite(y(:))), ...
        'Invalid spatial map for PC1 selection.');
end

function z=logSphereZ(k)
    k=double(k(:));
    z=zeros(size(k));
    a=k<1e-3; b=k>=1e-3 & k<20; c=k>=20;
    t=k(a);z(a)=log(4*pi)+log1p(t.^2/6+t.^4/120);
    t=k(b);z(b)=log(4*pi)+log(sinh(t)./t);
    t=k(c);z(c)=log(2*pi)+t-log(t)+log1p(-exp(-2*t));
end
