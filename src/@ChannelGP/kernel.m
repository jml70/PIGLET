function H_k = kernel(obj)
    % Compute the Fourier-Spline kernel coefficients based on the 
    % factorisation of the kernel within obj.kernelFactor
    %
    % Inputs:
    %   obj         (1,1) ChannelGP object
    % Outputs:
    %   kernel      (n_x1*3, n_x1*3, n_k2, n_k3) double
    %                 positive definite Fourier-Spline coefficients of the kernel

    H_k = pagemtimes(obj.kernelFactor, 'none', obj.kernelFactor, 'ctranspose');
end