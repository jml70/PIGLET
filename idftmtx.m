function [C, j] = idftmtx(rho)
    % [C, j] = idftmtx(rho)
    % 
    % for the (2M+1,1) vector of weights rho, return the convolution matrix C
    % such that
    %
    %   F = ifft(G, [], 1) .* rho
    %     = pagemtimes(C, G)
    %
    % optionally if the second argument j is requested, return and index j
    % so that 
    %   F = C * G(j,1) + conj(Lambda) * conj(G(j,1))
    % when F is a real valued signal
    arguments
        rho         (:,1)
    end
    N       = length(rho);
    assert(mod(N,2) == 1, 'expected length(rho) to be odd')
    M       = (N+1)/2;

    %% evaluate inverse discrete Fourier transform matrix
    C  = conj(dftmtx(N))/N;
    C  = rho(:) .* C; % apply weighting function

    if nargout < 2
        return;
    end

    %% return index for real valued inverse DFT
    j          = 1 : M;
    C          = C(:,1:M);
    C(:,1)     = C(:,1)/2; % correct for repeated mode at j=1

