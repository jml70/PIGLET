function Rij = covarianceTensor(obj, xp, xq, m, n, deriv, property)
    % covarianceTensor(xp, xq, m, n)
    % 
    % Evaluate the two-point covariance R(xp, xq) for
    % all pairs of data points xp and xq
    %
    % Input:
    %   xp      (3,P)   3D spatial coordinates of P points at tau(m)
    %   xq      (3,Q)   3D spatial coordinates of Q points at tau(n)
    %   m       (1,1)   time lag for first set of feature points
    %   n       (1,1)   time lag for second set of feature points
    %   deriv   (1,6)   spatial derivative to evaluate = [0 0 0 0 0 0]
    % Output:
    %   R       (3,P,3,Q) covariance between velocity vectors
    arguments
        obj     (1,1) ChannelFlowCorrelation
        xp      (3,:) double
        xq      (3,:) double
        m       (1,1) double {mustBePositive,mustBeInteger} = 1
        n       (1,1) double {mustBePositive,mustBeInteger} = 1
        deriv   (1,6) double {mustBeNonnegative,mustBeInteger} = [0 0 0 0 0 0]
        property(1,:) = 'UU'
    end
    P           = size(xp, 2);
    Q           = size(xq, 2);
    assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
    assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);
    icorrel     = obj.pairmap(m, n); % index of correlation function

    %% sort by x1,x1' coordinate
    [~,porder]  = sort(xp(1,:));
    [~,qorder]  = sort(xq(1,:));
    
    %% exhaustively index all particle pairs
    [pp,qq]     = ndgrid(porder, qorder);
    pp          = pp(:);
    qq          = qq(:);
    n_pairs     = numel(pp);

    %% iterate over chunks 
    % splitting into smaller chunks allows for parallelisation,
    % cache optimisation and reduced memory footprint
    chunksize   = 4e3; 
    i0          = 1 : chunksize : n_pairs;
    n_chunks    = length(i0);
    Rij_chunks  = cell(n_chunks,1);
    parfor c = 1 : n_chunks
        %% select pairs within chunk
        rng         = i0(c):min(i0(c)+chunksize-1, n_pairs);
        pprng       = pp(rng);
        qqrng       = qq(rng);
        n_xi        = numel(pprng);

        %% evaluate relative coordinates
        % two point correlation obeys the translation similarity
        %   R(x1', x2', x3', x1, x2, x3) 
        %       = R(x1', 0, 0, x1, x2 - x2', x3 - x3') 
        %       = R0(x1', x1, r2, r3)
        x1p         = xp(1,pprng);
        x1          = xq(1,qqrng);
        r2          = xq(2,qqrng) - xp(2,pprng);
        r3          = xq(3,qqrng) - xp(3,pprng);

        %% evaluate spline interpolant
        % find order of derivatives in x1', x1, r2 and r3
        % directions
        deriv4          = [deriv(1), deriv(4), deriv(2)+deriv(5), deriv(3)+deriv(6)];
        % sign of derivative changes because
        %   d/dx2' = -d/dx2
        %   d/dx3' = -d/dx3
        % count # of sign changes and flip sign of result 
        flipsign        = mod(deriv(2)+deriv(3), 2) == 1;
        flipsign        = 1 - 2 * flipsign;

        [~,jmat,smat]   = obj.splinebasis([x1p;x1;r2;r3], deriv4);%working
        Rij_chunks{c}   = flipsign * reshape(sum(smat .* reshape(obj.alphaR(jmat,:,icorrel), [size(jmat) 9]), 2), [n_xi 9]);
        %Rij_chunks{c}   = zeros(n_xi, 9);
        %for ip = 1 : n_xi
        %    Rij_chunks{c}(ip,:)= flipsign * smat(ip,:) * obj.alphaR(jmat(ip,:), :, icorrel);
        %end
    end

    %% reshape
    Rij         = cell2mat(Rij_chunks);
    % Rij is (n_pairs,9) array, need to convert to (3,P,3,Q) array
    Rij         = reshape(Rij, [P Q 3 3]);
    Rij         = permute(Rij, [3 1 4 2]);

    %% undo sort
    Rij(:,porder,:,qorder) = Rij;
end
