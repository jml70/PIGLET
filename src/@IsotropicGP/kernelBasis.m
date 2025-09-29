function [RLL,RNN] = kernelBasis(obj, r, deriv, kappa)
    % kernelBasis evaluates the basis functions for the kernel
    % used to represent the two-point velocity correlation function
    %
    % Input:
    %   obj     IsotropicGP
    %   r       (1,:) double radial coordinate at which to evaluate basis functions
    % Optional input arguments:
    %   deriv   (1,1) double order of derivative to evaluate
    %               0: function value
    %               1: first derivative
    %               2: second derivative
    %   kappa   (1,:) double wavenumber coordinate (default obj.kappa)
    % Output:
    %   RLL     (n_r, n_kappa) longitudinal correlation basis functions evaluated at r
    %   RNN     (n_r, n_kappa) transverse correlation basis functions evaluated at r
    arguments
        obj     (1,1) IsotropicGP
        r       (1,:) double
        deriv   (1,1) double {mustBeMember(deriv,0:2)} = 0; % order of derivative to evaluate
        kappa   (1,:) double = obj.kappa; % allow custom kappa
    end

    if strcmpi(obj.kernelType, 'sinc')
        [RLL,RNN] = obj.sincBasis(r, deriv, kappa);
    elseif strcmpi(obj.kernelType, 'gaussian')
        [RLL,RNN] = obj.gaussianBasis(r, deriv, kappa);
    else
        error('kernel type %s not recognised', obj.kernelType);
    end
end