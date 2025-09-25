function Rpq = covarianceTensor(obj, xp, xq, options)
    % covarianceTensor(xp, xq, m, n)
    % 
    % Evaluate the two-point covariance R(xp, xq) for
    % all pairs of data points xp and xq
    %
    % Input:
    %   xp      (3,P)   3D spatial coordinates of P points
    %   xq      (3,Q)   3D spatial coordinates of Q points
    % Output:
    %   R       (3,P,3,Q) covariance between velocity vectors
    arguments
        obj     (1,1) ChannelGP
        xp      (3,:) double
        xq      (3,:) double
        options.Approximate (1,1) logical = true    % evalate kernel approximately?
        options.Matrix      (1,1) logical = false   % return covariance as a (3P,3Q) matrix?
    end
    P           = size(xp, 2);
    Q           = size(xq, 2);
    assert(obj.timeDimension == false, 'time-dependent covariance not implemented yet');

    %% approximate method: use splines
    if options.Approximate
        Rpq     = obj.covarianceTensorApproximate(xp,xq,'Matrix',options.Matrix);
        return;
    end

    %% exact method: evaluate feature vector for each position q
    n_spline    = obj.n_basis(1);
    B0_q        = obj.splinebasis(xq(1,:),0);
    Phi         = blkdiag(B0_q, B0_q, B0_q); % (3Q, 3*n_spline)
    Phi         = full(Phi); % convert to full matrix for pagemtimes
    maxchunk    = feature('numcores')*16;
    n_chunks    = ceil(Q/maxchunk);
    Rpq         = cell(1,1,1,n_chunks);

    % reconstruct kernel from its factorisation
    % kernel is (3*n_spline,3*n_spline,n_k2,n_k3)
    kernel      = pagemtimes(obj.kernelFactor, 'none', obj.kernelFactor, 'ctranspose');

    for q0 = 1 : maxchunk : Q
        q           = q0 : min(q0+maxchunk-1, Q);
        chunk       = ceil(q0/maxchunk);
        chunklen    = length(q);
        % evaluate inner product with spline basis
        H_dot_Phi   = pagemtimes(kernel, Phi(q,:)'); %(3*n_spline,3*chunklen,n_k2,n_k3)
        % reshape to (n_spline,3,n_k2,n_k3,3,chunklen)
        H_dot_Phi   = reshape(H_dot_Phi, n_spline, 3, chunklen, 3, obj.n_k2, obj.n_k3);
        H_dot_Phi   = permute(H_dot_Phi, [1 2 5 6 4 3]);
        % evaluate complex exponential term directly
        phase_x2    = exp(+1i*obj.k2vec(:)*xq(2,q));
        phase_x3    = exp(+1i*obj.k3vec(:)*xq(3,q));
        phase_x2    = reshape(phase_x2, [1 1 obj.n_k2 1 1 chunklen]);
        phase_x3    = reshape(phase_x3, [1 1 1 obj.n_k3 1 chunklen]);
        % evaluate feature vector for each velocity component
        feature123  = H_dot_Phi .* phase_x2 .* phase_x3;
        feature123  = reshape(feature123, n_spline, 3, obj.n_k2, obj.n_k3, []);
        Rpi_at_q    = obj.evaluateWeightsAt(feature123, xp);
        Rpi_at_q    = reshape(Rpi_at_q, 3, P, 3, chunklen);
        Rpq{1,1,1,chunk} = Rpi_at_q;
    end
    Rpq = cell2mat(Rpq);

    %% optionally, return as matrix
    if options.Matrix
        Rpq = reshape(Rpq, [3*P, 3*Q]);
    end
end
